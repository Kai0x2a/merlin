"""Diagnostic: cost of an in-region collective when compute sits between collectives (j111: ~3 ms per TP16 all-reduce
interleaved with attention kernels vs 25 us back to back in the j85 probe). 64 ranks, one process per core.

    python -m merlin.serving.ergo.neuron.bench.bench_coll_interleave --out DIR

For each (group, between) a region of L = 8 steps [between-op; all_reduce(y [rows, 8192] bf16) over the group] is timed
against the same region without the all-reduce; per-collective cost = difference / L. Between-ops: none (back to
back), elementwise (y * 1.0001), matmul ([rows, 8192] x [8192, 1024] bf16), nki (a small NKI kernel: y + 1).
Also records how many NEFFs each compiled region produced (native backend hook). Rank 0 writes coll_interleave.jsonl.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import time
import traceback

import libtorch_neuronx_lite.compile.native_backend as _nb

_NEFFS = []
_resolve = _nb._resolve_neff


def _record(artifact):
    r = _resolve(artifact)
    _NEFFS.append(r[0])
    return r


_nb._resolve_neff = _record


def _mid(v):
    v = sorted(v)
    q = len(v) // 4
    return statistics.mean(v[q:len(v) - q])


def add1(x):
    import nki.isa as nisa
    import nki.language as nl

    R, C = x.shape
    t = nl.ndarray((R, C), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(t, x)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0)
    out = nl.ndarray((R, C), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(out, t)
    return out


def main_rank(rank, world, args):
    import nki
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    from merlin.serving.ergo.neuron import runtime as rt

    mesh = {"tp16": [list(range(16 * g, 16 * g + 16)) for g in range(world // 16)],
            "tp8": [list(range(8 * g, 8 * g + 8)) for g in range(world // 8)]}
    groups = {"world": dist.group.WORLD}
    for name, cells in mesh.items():
        for cell in cells:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, cells)
                groups[name] = pg
    dev = rt.device(0)
    k_add = wrap_nki(nki.jit(add1))
    Wm = (torch.randn(8192, 1024) * 0.01).to(torch.bfloat16).to(dev)
    L = 8
    for gname in ("tp16", "tp8", "world"):
        pg = groups[gname]
        for rows in (1, 8):
            y0 = torch.ones(rows, 8192, dtype=torch.bfloat16, device=dev)
            for between in ("none", "elementwise", "matmul", "nki"):
                rec = dict(group=gname, rows=rows, between=between, L=L)
                try:
                    def mid_op(y):
                        if between == "elementwise":
                            return y * 1.0001
                        if between == "matmul":
                            z = y @ Wm
                            return y + z[:, :1].repeat(1, 8192) * 0.0
                        if between == "nki":
                            return k_add[2](y)
                        return y

                    def reg(y, coll, n=L):
                        for _ in range(n):
                            y = mid_op(y)
                            if coll:
                                y = fc.all_reduce(y, "sum", pg) * (1.0 / 64)
                        return y

                    n0 = len(_NEFFS)
                    f_c = rt.compile(lambda y: reg(y, True))
                    f_n = rt.compile(lambda y: reg(y, False))
                    f_c4 = rt.compile(lambda y: reg(y, True, 4 * L))
                    f_n4 = rt.compile(lambda y: reg(y, False, 4 * L))
                    for f in (f_c, f_n, f_c4, f_n4):
                        for _ in range(3):
                            rt.wait(f(y0))
                    rec["neffs_compiled"] = len(set(_NEFFS[n0:]))
                    lat = {"c": [], "n": [], "c4": [], "n4": []}
                    for _ in range(args.iters):
                        for k, f in (("c", f_c), ("n", f_n), ("c4", f_c4), ("n4", f_n4)):
                            dist.all_reduce(torch.zeros(1))
                            t0 = time.perf_counter()
                            rt.wait(f(y0))
                            lat[k].append((time.perf_counter() - t0) * 1e3)
                    rec["with_ms"], rec["without_ms"] = _mid(lat["c"]), _mid(lat["n"])
                    rec["per_coll_us"] = (rec["with_ms"] - rec["without_ms"]) / L * 1e3
                    rec["with4_ms"], rec["without4_ms"] = _mid(lat["c4"]), _mid(lat["n4"])
                    # slope between the L and 4L stacks: per-collective cost without the per-region launch skew
                    rec["slope_coll_us"] = ((rec["with4_ms"] - rec["without4_ms"]) - (rec["with_ms"] - rec["without_ms"])) / (3 * L) * 1e3
                    rec["ok"] = True
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, err=f"{type(e).__name__}: {e}"[-400:], tb=traceback.format_exc()[-1200:])
                dist.all_reduce(torch.zeros(1))
                if rank == 0:
                    print("ROW " + json.dumps(rec), flush=True)
                    with open(os.path.join(args.out, "coll_interleave.jsonl"), "a") as fo:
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
    import multiprocessing as mpp
    import socket

    from merlin.serving.ergo.neuron.bench.bench_attn import parse_cores

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench"))
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "0"))
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:63182")
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    ctx = mpp.get_context("spawn")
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
