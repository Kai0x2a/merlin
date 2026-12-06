"""j93 bisection at world 8 (bringup8 shapes: R 1024 prefill rows, EP8 = 32 local experts per core, C 512, host
tables): compile time of the option-A prefill region and of its pieces, each case in fresh rank processes with a
wall budget (a case that does not finish is killed and reported as a timeout, the next case still runs).
Rank 0 compiles (native_precompile), the other ranks then hit the cache; then every rank runs it 3 times.
    python -m merlin.serving.ergo.neuron.bench.repro_j93_world [--cases a2a,kern_a2a,...] [--budget 900] [--out DIR]
Cases: check (kernel + a2a + owner_sum + all-gather, rows 0..15 vs an fp32 reference) | a2a | kern_a2a | a2a_own | kern_a2a_own | ag_perm | shared | full (engine's moe_post_prefill_body) |
       split (two regions: kernel + a2a + owner_sum, then all-gather + perm + shared expert + norms)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time

WORLD, R, H, E_L, I, E, ISH = 8, 1024, 8192, 32, 4096, 256, 1024


def _rank(rank, port, case, out_dir, cores):
    os.setpgrp()
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(4)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.compile.native_backend import native_precompile, register
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh
    import torch._dynamo
    import torch.distributed._functional_collectives as fc

    torch._dynamo.config.cache_size_limit = 64
    pg = dist.group.WORLD
    register_mesh(pg.group_name, [list(range(WORLD))])
    be = register()
    comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    MD.build_kernels()
    dev = torch.device("neuron:0")
    t00 = time.time()

    def say(**k):
        if rank == 0:
            print("ROW " + json.dumps(dict(case=case, t=round(time.time() - t00, 1), **k)), flush=True)

    ar = lambda t, name: fc.all_reduce(t, "sum", pg)  # noqa: E731
    a2a = lambda t, name: fc.all_to_all_single(t.contiguous(), None, None, pg)  # noqa: E731
    ag = lambda t, name: fc.all_gather_tensor(t.contiguous(), 0, pg)  # noqa: E731
    g = torch.Generator().manual_seed(2)
    C = int(max(64, -(-4 * (R * 8 / WORLD ** 2) // 64) * 64))
    W = int(E_L + -(-2 * (R * 8 // WORLD) // 128))
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, H, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
    L = MD.ep_layer_weights(up, up_s, down, dn_s, nw, torch.zeros(H, E, dtype=torch.bfloat16), torch.zeros(E),
                            list(range(E_L)))
    L["local"] = torch.arange(rank * E_L, (rank + 1) * E_L)
    h = torch.randn(R, H, generator=g).to(torch.bfloat16)
    ids = torch.argsort(torch.rand(R, E, generator=g), dim=1)[:, :8]
    w8 = (torch.rand(R, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    owner = torch.arange(R) % WORLD
    own = torch.arange(rank, R, WORLD)
    t = MD.prefill_tables_host(ids, w8, owner, own, L["local"], rank, WORLD, W, C)
    t.pop("overflow")
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    td = {k: v.to(dev) for k, v in t.items()}
    tb = dict(item_e=td["item_e"], item_src=td["item_src"], n_items=td["n_items"])
    a2 = dict(slot_dst=td["slot_dst"], gidx=td["gidx"], w_own=td["w_own"])
    perm = torch.tensor([(q % WORLD) * (R // WORLD) + q // WORLD for q in range(R)]).to(dev)
    sh_up_T = (0.02 * torch.randn(ISH, H, generator=g)).to(torch.bfloat16).to(dev)
    sh_down = (0.02 * torch.randn(ISH, H, generator=g)).to(torch.bfloat16).to(dev)
    n = {k: torch.ones(H).to(dev) for k in ("shared_norm", "post_ffn_norm")}
    n["post_ffn_residual"] = torch.zeros(H).to(dev)
    x = torch.randn(R, H, generator=g).to(dev)
    hd = h.to(dev)
    send_in = torch.randn(WORLD * C, H, generator=g).to(torch.bfloat16).to(dev)
    own_in = torch.randn(R // WORLD, H, generator=g).to(torch.bfloat16).to(dev)

    def kern(h_):
        xa = torch.cat([h_, h_.new_zeros(1, H)])
        return MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"],
                                         tb["item_src"], tb["n_items"], a2["slot_dst"], send_rows=WORLD * C,
                                         dn_qb=bool(L.get("lr")))

    def post(x_, h_, own_):  # second half of the region (split case, region 2)
        routed = ag(own_.float(), "moe_ep").index_select(0, perm)
        sh = (torch.relu((h_ @ sh_up_T.T).float()).square().to(torch.bfloat16) @ sh_down).float()
        f = routed + NO._rms(ar(sh, "dense_tp"), n["shared_norm"], 1e-12)
        return NO._gate(NO._rms(f, n["post_ffn_norm"], 1e-12), x_, n["post_ffn_residual"])

    steps = {  # case -> list of (fn, args producer)
        "a2a": [(lambda s: a2a(s, "") * 1, lambda prev: (send_in,))],
        "kern_a2a": [(lambda h_: a2a(kern(h_)[:WORLD * C], ""), lambda prev: (hd,))],
        "a2a_own": [(lambda s: MD._kern("owner_sum")[2](a2a(s, ""), a2["gidx"], a2["w_own"]),
                     lambda prev: (send_in,))],
        "kern_a2a_own": [(lambda h_: MD._kern("owner_sum")[2](a2a(kern(h_)[:WORLD * C], ""), a2["gidx"],
                                                               a2["w_own"]), lambda prev: (hd,))],
        "ag_perm": [(lambda o: ag(o.float(), "").index_select(0, perm), lambda prev: (own_in,))],
        "shared": [(lambda h_: NO._rms(ar((torch.relu((h_ @ sh_up_T.T).float()).square().to(torch.bfloat16)
                                              @ sh_down).float(), ""), n["shared_norm"], 1e-12),
                    lambda prev: (hd,))],
        "full": [(lambda x_, h_: NO.moe_post_prefill_body(x_, h_, L, tb, a2, perm, sh_up_T, sh_down, n, world=WORLD,
                                                         C=C, ar=ar, a2a=a2a, ag=ag), lambda prev: (x, hd))],
        "check": [(lambda h_: ag(MD._kern("owner_sum")[2](a2a(kern(h_)[:WORLD * C], ""), a2["gidx"], a2["w_own"])
                                 .float(), "").index_select(0, perm), lambda prev: (hd,))],
        "split": [(lambda h_: MD._kern("owner_sum")[2](a2a(kern(h_)[:WORLD * C], ""), a2["gidx"], a2["w_own"]),
                   lambda prev: (hd,)),
                  (post, lambda prev: (x, hd, prev))],
    }[case]
    fns = [(comp(f), a) for f, a in steps]
    dist.all_reduce(torch.zeros(1))  # dist.barrier fails on Neuron lite (j115)
    if rank == 0:
        prev = None
        for i, (f, a) in enumerate(fns):
            t0 = time.time()
            with native_precompile():
                prev = f(*a(prev))
            say(step=i, compile_s=round(time.time() - t0, 1))
    dist.all_reduce(torch.zeros(1))  # dist.barrier fails on Neuron lite (j115)
    t0 = time.time()
    prev = None
    for f, a in fns:
        prev = f(*a(prev))
    o = prev[0] if isinstance(prev, (tuple, list)) else prev
    o.reshape(-1)[:1].cpu()
    say(first_call_s=round(time.time() - t0, 1))
    ts = []
    for _ in range(3):
        dist.all_reduce(torch.zeros(1))  # dist.barrier fails on Neuron lite (j115)
        t0 = time.perf_counter()
        prev = None
        for f, a in fns:
            prev = f(*a(prev))
        o = prev[0] if isinstance(prev, (tuple, list)) else prev
        o.reshape(-1)[:1].cpu()
        ts.append((time.perf_counter() - t0) * 1e3)
    say(call_ms=[round(v, 2) for v in ts], finite=bool(torch.isfinite(o.float().cpu()).all()))
    if case == "check" and rank == 0:  # routed rows 0..15 vs the fp32 reference (every rank holds the same weights,
        got, NR = o.float().cpu()[:16], 16  # global expert e = rank * E_L + slot -> slot e % E_L)
        ref = torch.zeros(NR, H)
        for t_ in range(NR):
            for k_ in range(8):
                sl = int(ids[t_, k_]) % E_L
                z = h[t_:t_ + 1].float() @ up[sl].float()
                hh = (torch.relu(z * up_s[sl]) ** 2).to(torch.bfloat16).float()
                y = (hh @ down[sl].float()) * dn_s[sl]
                oo = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-12) * nw[sl]).to(torch.bfloat16).float()
                ref[t_] += oo[0] * w8[t_, k_]
        say(rel_err=round(((got - ref).norm() / ref.norm()).item(), 6))
    dist.all_reduce(torch.zeros(1))  # dist.barrier fails on Neuron lite (j115)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="check,a2a,ag_perm,shared,kern_a2a,a2a_own,kern_a2a_own,split,full")
    ap.add_argument("--budget", type=float, default=900)
    args = ap.parse_args()
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    cores = sorted(int(c) for c in vis.split(",") if c.strip())[:WORLD]
    assert len(cores) == WORLD, vis
    ctx = mp.get_context("spawn")
    for case in args.cases.split(","):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        procs = [ctx.Process(target=_rank, args=(r, port, case, None, cores)) for r in range(WORLD)]
        for p in procs:
            p.start()
        t0, rc = time.time(), 0
        while any(p.exitcode is None for p in procs) and time.time() - t0 < args.budget:
            time.sleep(2)
            if any(p.exitcode not in (None, 0) for p in procs):
                rc = 1
                break
        status = "ok" if all(p.exitcode == 0 for p in procs) else ("error" if rc else "timeout")
        for p in procs:
            if p.exitcode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)  # the rank and its neuronx-cc children
                except ProcessLookupError:
                    pass
        for p in procs:
            p.join(timeout=30)
        print("ROW " + json.dumps(dict(case=case, status=status, wall_s=round(time.time() - t0, 1))), flush=True)
        time.sleep(5)
    sys.exit(0)


if __name__ == "__main__":
    main()
