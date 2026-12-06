"""Collectives microbenchmark for the v0 layout (docs/DESIGN.md "Layout decision (v0)"): one process per logical
NeuronCore, in-graph functional collectives through the TorchNeuron lite backend (what the engine uses).

    python -m merlin.serving.ergo.neuron.bench.bench_coll --out $VIBESYS_ARTIFACTS_DIR [--world 64] [--quick]

Groups (rank r on core r): world; at world 64 the layout presets' core cells: tp8 / cp8 of v0-c32 (chipstride8: TP8 =
one core per chip on 8 chips, CP8 = the 4 cores of chips j and j + 8; probe-verified, stride-8 cells fail) and the v1
candidates tp16 / cp4 / kvpair of v1-c32 (chippair16); below 64 ranks consecutive tp8 and stride-8 "cp" cells.
Cases (bf16 unless noted; "total" = the full gathered / reduced tensor):
  world all_gather / reduce_scatter / all_reduce at totals 64 KiB .. 256 MiB (MoE all-gather dispatch: decode
    32-128 rows x 16 KiB = 0.5-2 MiB, prefill 16k rows = 256 MiB per layer)
  cp8 all_gather of Q [B, 8, 128] bf16 and of partials [B, 8, 130] fp32 (o + max + sum), B in 4 / 32 / 64
  tp8 all_reduce of o-proj partials [rows, 8192] (fp32 and bf16), rows 8 / 64 / 512 / 2048
  world all_to_all (equal splits), 64 KiB .. 32 MiB sent per rank (MoE prefill combine, option A)
Each case is compiled with K = 1 and K = 8 chained collectives in one graph: per-op time = (t8 - t1) / 7 (launch
overhead removed), launch time = t1. Times: median of synced launches (host wall). Compilation: rank 0 precompiles
every graph (native_precompile), then all ranks run them (compile-cache hits).
Writes out/collectives.json (rows for the simulator) and out/collectives.md.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time

KiB, MiB = 1 << 10, 1 << 20


def cases(world: int, quick: bool):
    out = []
    totals = [64 * KiB, 256 * KiB, 1 * MiB, 4 * MiB, 16 * MiB, 64 * MiB, 256 * MiB]
    if quick:
        totals = [256 * KiB, 4 * MiB, 64 * MiB]
    for op in ("all_gather", "reduce_scatter", "all_reduce"):
        for tot in totals:
            n = tot // 2  # bf16 elements of the full tensor
            per = n // world
            if op == "all_gather":
                shape = (per // 8192 or 1, min(per, 8192))
            elif op == "reduce_scatter":
                r = max(world, n // 8192)
                shape = (r, n // r)
            else:
                shape = (n // 8192 or 1, min(n, 8192))
            out.append(dict(op=op, group="world", shape=shape, dtype="bfloat16", total_bytes=tot))
    a2a = [64 * KiB, 1 * MiB, 8 * MiB, 32 * MiB] if not quick else [1 * MiB, 32 * MiB]
    for per in a2a:  # bytes each rank sends (MoE prefill combine at T = 16k: ~32 MiB per core per layer)
        n = per // 2
        rows = max(world, n // 8192)
        rows -= rows % world
        out.append(dict(op="all_to_all", group="world", shape=(rows, n // rows), dtype="bfloat16",
                        what="MoE combine: per-route rows to the owning DP group", total_bytes=per * world))
    for B in (4, 32, 64):
        cp = max(world // 8, 1)
        out.append(dict(op="all_gather", group="cp8", shape=(B, 8, 128), dtype="bfloat16", what="Q all-gather",
                        total_bytes=B * 8 * 128 * 2 * cp))
        out.append(dict(op="all_gather", group="cp8", shape=(B, 8, 130), dtype="float32",
                        what="CP partial (o, m, l) exchange", total_bytes=B * 8 * 130 * 4 * cp))
    for rows in (8, 64, 512, 2048):
        for dt in ("float32", "bfloat16"):
            out.append(dict(op="all_reduce", group="tp8", shape=(rows, 8192), dtype=dt, what="o-proj partial",
                            total_bytes=rows * 8192 * (4 if dt == "float32" else 2)))
    if world == 64:  # v1 candidate cells (chippair16): TP16 o-proj, CP4 Q / partials, KV-split pair LSE merge
        for rows in (8, 64, 512, 2048):
            out.append(dict(op="all_reduce", group="tp16", shape=(rows, 8192), dtype="bfloat16",
                            what="v1 o-proj partial", total_bytes=rows * 8192 * 2))
        for B in (4, 32, 64):
            out.append(dict(op="all_gather", group="cp4", shape=(B, 4, 128), dtype="bfloat16", what="v1 Q all-gather",
                            total_bytes=B * 4 * 128 * 2 * 4))
            out.append(dict(op="all_gather", group="cp4", shape=(B, 4, 130), dtype="float32",
                            what="v1 CP partial exchange", total_bytes=B * 4 * 130 * 4 * 4))
            out.append(dict(op="all_gather", group="kvpair", shape=(B, 4, 130), dtype="float32",
                            what="v1 KV-split pair partial exchange", total_bytes=B * 4 * 130 * 4 * 2))
    return out


def body_factory(op, group, K):
    import torch.distributed._functional_collectives as fc

    def f(x):
        y = x
        for _ in range(K):
            if op == "all_gather":
                y = fc.all_gather_tensor(y.contiguous(), 0, group)[:x.shape[0]] * 1
            elif op == "reduce_scatter":
                z = fc.reduce_scatter_tensor(y.contiguous(), "sum", 0, group)
                y = z.repeat(y.shape[0] // z.shape[0], *([1] * (z.dim() - 1)))
            elif op == "all_to_all":
                y = fc.all_to_all_single(y.contiguous(), None, None, group) * 1
            else:
                y = fc.all_reduce(y, "sum", group) * (1.0 / 64)
        return y

    return f


def _rank(rank, world, port, args):
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(args.cores[rank])
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.compile.native_backend import native_precompile, register
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    groups = {"world": dist.group.WORLD}
    from merlin.serving.ergo.neuron.engine import layout as LY
    if world == 64:  # the probe-verified v0 cells (stride-8 cells fail at NEFF schedule, j75) + v1 candidate cells
        v0, v1 = LY.PRESETS["v0-c32"], LY.PRESETS["v1-c32"]
        meshes = (("tp8", v0.core_groups("attn_tp")), ("cp8", v0.core_groups("global_cp")),
                  ("tp16", v1.core_groups("attn_tp")), ("cp4", v1.core_groups("global_cp")),
                  ("kvpair", v1.core_groups("kv_split")))
    else:
        meshes = (("tp8", [list(range(s, s + 8)) for s in range(0, world, 8)]),
                  ("cp8", [list(range(t, world, 8)) for t in range(8)]))
    for name, mesh in meshes:
        for cell in mesh:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, mesh)
                groups[name] = pg
    be = register()
    dev = torch.device("neuron:0")
    log = open(os.path.join(args.out, f"rank{rank}.log"), "w") if rank else sys.stdout
    t0 = time.time()

    def say(*a):
        print(f"[{time.time() - t0:7.1f}s r{rank}]", *a, file=log, flush=True)

    todo = cases(world, args.quick)
    fns = {}
    for ci, c in enumerate(todo):
        for K in (1, 8):
            fns[ci, K] = torch.compile(body_factory(c["op"], groups[c["group"]], K), backend=be, fullgraph=True,
                                       dynamic=False)
    xs = {ci: torch.ones(c["shape"], dtype=getattr(torch, c["dtype"])).to(dev) for ci, c in enumerate(todo)}
    dist.all_reduce(torch.zeros(1))
    if rank == 0:  # compile everything once, one graph at a time (j83: 104 queued compiles -> posix_spawn failed);
        for n, ((ci, K), f) in enumerate(fns.items()):  # the other ranks then hit the cache
            with native_precompile():
                f(xs[ci])
            if n % 10 == 0:
                say("precompiled", n + 1, "/", len(fns))
        say("precompiled", len(fns))
    dist.all_reduce(torch.zeros(1))
    rows = []
    for ci, c in enumerate(todo):
        res = {}
        for K in (1, 8):
            f, x = fns[ci, K], xs[ci]
            for _ in range(3):
                f(x).reshape(-1)[:1].cpu()
            ts = []
            for _ in range(args.iters):
                dist.all_reduce(torch.zeros(1)) if args.align else None
                t = time.perf_counter()
                f(x).reshape(-1)[:1].cpu()
                ts.append((time.perf_counter() - t) * 1e3)
            res[K] = statistics.median(ts)
        per_op = (res[8] - res[1]) / 7
        r = dict(c, shape=list(c["shape"]), ranks={"world": world, "tp8": 8, "cp8": max(world // 8, 1), "tp16": 16,
                                                  "cp4": 4, "kvpair": 2}[c["group"]],
                 launch_ms_k1=round(res[1], 4), launch_ms_k8=round(res[8], 4), per_op_us=round(per_op * 1e3, 1),
                 algbw_GBps=round(c["total_bytes"] / max(per_op, 1e-6) / 1e6, 2) if per_op > 0 else None)
        rows.append(r)
        say(json.dumps(r))
        if rank == 0:  # incremental: a case that hangs / aborts later keeps the earlier rows
            with open(os.path.join(args.out, "collectives.partial.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
    if rank == 0:
        meta = dict(world=world, cores=args.cores, iters=args.iters, method="in-graph functional collectives, "
                    "TorchNeuron lite native backend, K=1 vs K=8 chained in one graph, synced host wall medians",
                    when=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
        with open(os.path.join(args.out, "collectives.json"), "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
        with open(os.path.join(args.out, "collectives.md"), "w") as f:
            f.write("| op | group | dtype | shape (per rank in) | total bytes | launch K=1 ms | per-op us | algbw GB/s |\n"
                    "|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r['op']} | {r['group']} | {r['dtype']} | {r['shape']} | {r['total_bytes']} | "
                        f"{r['launch_ms_k1']} | {r['per_op_us']} | {r['algbw_GBps']} |\n")
    dist.all_reduce(torch.zeros(1))


def main(argv=None):
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/coll"))
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--align", action="store_true", help="gloo barrier before every timed launch")
    args = ap.parse_args(argv)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    args.cores = sorted(int(c) for c in vis.split(",") if c.strip())[:args.world]
    assert len(args.cores) == args.world, vis
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, args.world, port, args)) for r in range(args.world)]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode:
                    for q in procs:
                        q.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
