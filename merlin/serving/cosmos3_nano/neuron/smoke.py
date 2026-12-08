"""Device smoke test: TP=4 compiled region with an in-graph all-reduce gives the full matmul.

    NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 python -m merlin.serving.cosmos3_nano.neuron.smoke
"""

from __future__ import annotations

import sys

from .launch import logger, spawn


def _main(rank, world, args):
    import torch
    import torch.distributed._functional_collectives as fc
    import torch.distributed as dist
    from libtorch_neuronx_lite.compile.native_backend import register

    log = logger(rank)
    dev = torch.device("neuron:0")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 512, generator=g).to(torch.bfloat16)
    w = torch.randn(512, 256, generator=g).to(torch.bfloat16) * 0.05
    ref = (x.float() @ w.float())
    k = 512 // world
    xs, ws = x[:, rank * k:(rank + 1) * k].to(dev), w[rank * k:(rank + 1) * k].to(dev)

    def body(a, b):
        return fc.all_reduce((a @ b).float(), "sum", dist.group.WORLD)

    f = torch.compile(body, backend=register(), fullgraph=True, dynamic=False)
    out = f(xs, ws).cpu()
    err = float((out - ref).norm() / ref.norm())
    log(f"rank {rank}: all-reduce matmul rel err {err:.3e}")
    if err > 1e-2:
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(spawn(_main, [0, 1, 2, 3], 29581, None))
