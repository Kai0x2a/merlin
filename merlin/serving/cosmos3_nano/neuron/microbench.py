"""Achievable rates of the primitives the backbone is built from, on one trn2.3xlarge (TP=4 SPMD), to set
speed-of-light (SOL) bounds next to the spec sheet:

  gemm   [N, 4096] @ [4096, 3072] BF16 (the per-rank gate/up shape), chained K times in one graph
  ar     all-reduce of [N, 4096] FP32 / BF16 over the 4 ranks (the per-layer o_proj / down_proj sum)
  exp    softmax-style exp over [8, Q, M] FP32 (the gen attention's score tensor per query chunk)
  hbm    weight streaming: x[1, 4096] @ W[4096, 3072] over K distinct weights (decode GEMV)

    PATH=~/venvs/merlin/bin:$PATH NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 \
    python -m merlin.serving.cosmos3_nano.neuron.microbench [--n 9472]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from .launch import logger, spawn


def _main(rank, world, args):
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.compile.native_backend import register

    log = logger(rank)
    dev = torch.device("neuron:0")
    be = register()
    comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    K, N = args.k, args.n
    res = {}

    def timeit(f, *a, reps=5):
        f(*a)[0].reshape(-1)[:1].cpu()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            f(*a)[0].reshape(-1)[:1].cpu()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    g = torch.Generator().manual_seed(rank)
    x = (torch.randn(N, 4096, generator=g) * 0.1).to(torch.bfloat16).to(dev)
    w = (torch.randn(4096, 3072, generator=g) * 0.02).to(torch.bfloat16).to(dev)
    w2 = (torch.randn(3072, 4096, generator=g) * 0.02).to(torch.bfloat16).to(dev)

    def gemm(x, w, w2):  # chained so nothing folds: K x (N x 4096 x 3072 + N x 3072 x 4096)
        for _ in range(K):
            x = (x @ w) @ w2
        return (x,)

    t = timeit(comp(gemm), x, w, w2)
    res["gemm_tflops"] = 2 * 2 * N * 4096 * 3072 * K / t / 1e12

    for dt in (torch.float32, torch.bfloat16):
        def ar(x, dt=dt):
            y = x.to(dt)
            for _ in range(K):
                y = fc.all_reduce(y, "sum", dist.group.WORLD) * 0.25
            return (y,)

        t = timeit(comp(ar), x)
        nbytes = N * 4096 * (4 if dt == torch.float32 else 2)
        res[f"ar_{str(dt)[6:]}_ms_each"] = 1e3 * t / K
        res[f"ar_{str(dt)[6:]}_algbw_GBps"] = nbytes * K / t / 1e9  # payload / time (ring moves ~1.5x per phase)

    Q, M = 1024, N + 128
    s = (torch.randn(8, Q, M, generator=g)).to(torch.float32).to(dev)

    def ex(s):
        for _ in range(K):
            s = torch.exp(s - 1.0) * 0.5
        return (s,)

    t = timeit(comp(ex), s)
    res["exp_Gelem_per_s"] = 8 * Q * M * K / t / 1e9

    L = 24
    ws = [(torch.randn(4096, 3072, generator=g) * 0.02).to(torch.bfloat16).to(dev) for _ in range(L)]
    xv = (torch.randn(1, 4096, generator=g) * 0.1).to(torch.bfloat16).to(dev)

    def gemv(x, *ws):
        acc = x[:, :3072].float() * 0
        for wi in ws:
            acc = acc + (x @ wi).float()
        return (acc,)

    t = timeit(comp(gemv), xv, *ws)
    res["hbm_weight_stream_TBps"] = L * 4096 * 3072 * 2 / t / 1e12
    log("MICRO " + json.dumps({k: round(v, 3) for k, v in res.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=9472)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--port", type=int, default=29611)
    a = ap.parse_args()
    sys.exit(spawn(_main, [0, 1, 2, 3], a.port, a))


if __name__ == "__main__":
    main()
