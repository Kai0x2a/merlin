"""Collective costs for context-parallel attention (and the TP8 o-proj reduction), one process per core.

    python -m merlin.serving.ergo.neuron.bench.bench_attn_coll --out DIR [--grid cp]

Each rank: gloo world group, every cell of every partition created with dist.new_group + registered with the lite
runtime mesh registry (GLM engine `make_groups`). For each (partition, op, bytes per rank) two regions are compiled:
1 collective, and K = 65 chained collectives (each feeding the next, so they cannot overlap); the per-collective device
cost is (t_65 - t_1) / 64 of the synced wall-clock medians (GLM's slope method; no device profiles). Rank 0 writes one
JSONL row per case: {partition, op, bytes (per rank in), t1_ms, tK_ms, per_op_us, ok, err?}.

Partitions (64 ranks = cores 0-63, core = 4 * chip + slot):
  tp8        cells of 8 consecutive cores (2 chips)                    - TP8 groups
  cp8_s8     cells {i, i+8, ..., i+56}                                 - CP over the TP8 groups (stride 8)
  tp8_s4     cells {4 * (8 h + j) + s : j < 8}  (one core per chip, stride 4)
  cp8_mix    cells {32 h + s : h < 2, s < 4}  (the CP complement of tp8_s4)
  tp16_c / cp4_s16    TP16 on 4 consecutive chips, CP4 = {i, i+16, i+32, i+48}
  tp16_s4 / cp4_chip  TP16 = one core per chip on all 16 chips, CP4 = the 4 cores of a chip
  world      all 64
Ops: all_gather (dim 0), reduce_scatter (sum), all_to_all (equal splits), all_reduce.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import time
import traceback

K = 65


def partitions(world):
    p = {"pair": [[2 * i, 2 * i + 1] for i in range(world // 2)],
         "tp8": [list(range(g * 8, g * 8 + 8)) for g in range(world // 8)],
         "world": [list(range(world))]}
    if world == 64:
        p["cp8_s8"] = [[i + 8 * k for k in range(8)] for i in range(8)]
        p["tp8_s4"] = [[4 * (8 * h + j) + s for j in range(8)] for h in range(2) for s in range(4)]
        p["cp8_mix"] = [[32 * h + s + 4 * j for h in range(2) for s in range(4)] for j in range(8)]
        # TP16 x CP4, two candidate maps
        p["tp16_c"] = [list(range(16 * g, 16 * g + 16)) for g in range(4)]  # 4 consecutive chips
        p["cp4_s16"] = [[i + 16 * k for k in range(4)] for i in range(16)]  # its complement (stride 16)
        p["tp16_s4"] = [[4 * ch + s for ch in range(16)] for s in range(4)]  # one core per chip, all 16 chips
        p["cp4_chip"] = [list(range(4 * ch, 4 * ch + 4)) for ch in range(16)]  # the 4 cores of a chip
    return p


def grid_pair():
    """TP16-pair (adjacent cores) all-gathers of engine2's KV split: q [B, 4, 128] bf16 and partials [4, B, 8, 130] fp32."""
    KB = 1024
    return [("pair", "all_gather", b) for b in (4 * KB, 8 * KB, 33 * KB, 130 * KB, 1024 * KB)]


def grid_rest():
    """j81 aborted after the TP8 x CP8 part: the remaining maps, large messages last."""
    rest = [c for c in grid_cp() if c[0] not in ("cp8_mix", "tp8_s4", "tp8") or c[1] == "all_reduce"]
    return sorted(rest, key=lambda c: c[2])  # large messages last (an unsupported size can abort the process)


def grid_cp():
    KB, MB = 1024, 1024 * 1024
    cases = []
    for part in ("cp8_mix", "tp8_s4", "tp8"):
        for op, sizes in (("all_gather", (8 * KB, 64 * KB, 4 * MB)), ("all_to_all", (16 * KB, 128 * KB, 8 * MB)),
                          ("reduce_scatter", (128 * KB, 1 * MB))):
            for b in sizes:
                cases.append((part, op, b))
    # (cp8_mix all_gather of a 32 MB result is "not supported" by the runtime; 8 MB aborted the process in j81)
    # EP8 x ETP8 (C1 MoE): the same two partitions as tp8_s4 / cp8_mix; ETP partial sums (fp32 rows x 8192)
    for part in ("cp8_mix", "tp8_s4"):
        for b in (64 * KB, 512 * KB):
            cases.append((part, "all_reduce", b))
    # TP16 x CP4 (attention, KV split by context)
    for part in ("tp16_c", "cp4_s16", "tp16_s4", "cp4_chip"):
        for op, sizes in (("all_gather", (16 * KB, 1 * MB)), ("all_to_all", (64 * KB, 4 * MB)),
                          ("reduce_scatter", (256 * KB,)), ("all_reduce", (64 * KB,))):
            for b in sizes:
                cases.append((part, op, b))
    # world-64 EP all-to-all (decode rows x 16 KiB, prefill tiles)
    for b in (64 * KB, 512 * KB, 4 * MB, 16 * MB):
        cases.append(("world", "all_to_all", b))
    cases += [("tp8", "all_reduce", 64 * KB), ("tp8", "all_reduce", 512 * KB), ("world", "all_gather", 64 * KB)]
    return cases


def main_rank(rank, world, args):
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    from merlin.serving.ergo.neuron import runtime as rt

    parts = partitions(world)
    groups = {}
    for name, mesh in parts.items():
        if name == "world":
            groups[name] = dist.group.WORLD
            continue
        for cell in mesh:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, mesh)
                groups[name] = pg
    dev = rt.device(0)
    rows = []
    for part, op, nbytes in ({"rest": grid_rest, "pair": grid_pair}.get(args.grid, grid_cp)()):
        if part not in groups:
            continue
        pg = groups[part]
        n = len(parts[part][0])
        rec = dict(partition=part, op=op, bytes=nbytes, ranks=n)
        try:
            elems = nbytes // 4
            elems = max(n, elems // n * n)
            x = torch.ones(elems, dtype=torch.float32, device=dev)

            def one(t):
                if op == "all_gather":
                    return fc.all_gather_tensor(t, 0, pg)[: t.shape[0]] * 0.5
                if op == "reduce_scatter":
                    y = fc.reduce_scatter_tensor(t, "sum", 0, pg)
                    return torch.cat([y] * n) * (1.0 / n)
                if op == "all_to_all":
                    return fc.all_to_all_single(t, None, None, pg) * 1.0
                return fc.all_reduce(t, "sum", pg) * (1.0 / n)

            def chain(t, k):
                for _ in range(k):
                    t = one(t)
                return t

            f1 = rt.compile(lambda t: chain(t, 1))
            fk = rt.compile(lambda t: chain(t, K))
            for f in (f1, fk):
                for _ in range(3):
                    rt.wait(f(x))
            lat = {"t1": [], "tk": []}
            for _ in range(args.iters):  # interleaved, so host / skew drift hits both
                for name, f in (("t1", f1), ("tk", fk)):
                    t0 = time.perf_counter()
                    rt.wait(f(x))
                    lat[name].append((time.perf_counter() - t0) * 1e3)
            def mid(v):  # mean of the central half
                v = sorted(v)
                q = len(v) // 4
                return statistics.mean(v[q:len(v) - q])
            ts = {k: mid(v) for k, v in lat.items()}
            rec.update(t1_ms=ts["t1"], tK_ms=ts["tk"], per_op_us=(ts["tk"] - ts["t1"]) / (K - 1) * 1e3, ok=True)
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, err=f"{type(e).__name__}: {e}"[-600:], tb=traceback.format_exc()[-1500:])
        # keep the ranks together between cases (CPU barrier: dist.barrier fails on the lite device hooks)
        dist.all_reduce(torch.zeros(1))
        if rank == 0:
            print("ROW " + json.dumps(rec), flush=True)
            with open(os.path.join(args.out, "attn_coll.jsonl"), "a") as fo:
                fo.write(json.dumps(rec) + "\n")
    return 0


def _worker(rank, cores, port, args):
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(len(cores))
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "900")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    try:
        main_rank(rank, len(cores), args)
    finally:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def main():
    import multiprocessing as mp
    import socket

    from merlin.serving.ergo.neuron.bench.bench_attn import parse_cores

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench"))
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--grid", default="cp")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "0"))
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:63182")
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, cores, port, args)) for r in range(len(cores))]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode != 0:
                    for q in procs:
                        q.terminate()
    print(json.dumps(dict(done=True, rc=rc)), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
