"""SPMD launcher for one trn2.3xlarge chip: one process per logical NeuronCore, gloo world, in-graph collectives.

Pattern adapted (copied, not imported) from the glm5_flash / ergo launchers: each rank sees exactly one logical
core (``NEURON_RT_VISIBLE_CORES``), joins a gloo process group over TCP, and registers the world with the lite
runtime's mesh registry so ``torch.distributed._functional_collectives`` ops inside ``torch.compile`` regions
lower to device collectives. Rank 0 is the driver (host stages, scheduler, API); ranks 1.. follow its broadcasts.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time


def _worker(main, rank, cores, port, args):
    world = len(cores)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{port + 1}")
    os.environ.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
    # Every rank launches the same NEFF sequence, so in-graph collectives synchronize; the per-execution barrier
    # only adds host latency. Ranks may reach the first collective minutes apart while compiling: long timeout.
    os.environ.setdefault("NEURON_RT_DISABLE_EXECUTION_BARRIER", "1")
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    # neuronx-cc writes its log into the working directory: never the repo (neuron-safeguards item 3)
    os.chdir(tempfile.mkdtemp(prefix=f"cosmos3_r{rank}_"))
    import torch
    import torch.distributed as dist

    torch.set_num_threads(8 if rank == 0 else 3)  # rank 0 runs the host pipeline; followers only drive the device
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    if world > 1:
        from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

        register_mesh(dist.group.WORLD.group_name, [list(range(world))])
    try:
        main(rank, world, args)
    finally:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def spawn(main, cores: list[int], port: int, args) -> int:
    """Run ``main(rank, world, args)`` on every core; if one rank dies the rest are killed (they would hang)."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(main, r, cores, port, args)) for r in range(len(cores))]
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
    return rc


def logger(rank: int):
    t0 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s r{rank}]", *a, flush=True, file=sys.stdout)

    return log
