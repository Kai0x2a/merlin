"""NKI option-A prefill MoE layer at the C32 shapes, per piece (synthetic weights, 64 ranks, one process each):
world 64 EP ranks of 4 whole experts, 4 DP groups x TP16 owners, T = 1024 / 2048 gathered rows (R = T / 4 per
group), spread vs skewed routing (every row the same 8 experts). Each case is one compiled region (rank 0
precompiles, then every rank runs it); time = wall per call over N back-to-back calls (all ranks aligned by a gloo
all-reduce before; the slowest rank sets the pace), so it includes the region launch.

Cases per (T, routing):
  kern          prefill kernel (send-buffer mode, C 64)
  a2a_C{8,16,64} the all-to-all of the [64*C, H] bf16 send buffer
  osum          owner sum from the receive buffer (C 64)
  agperm        all-gather over attn_tp of the owned fp32 rows + token-order index_select
  rs_bf16 / rs_f32  reduce-scatter (world) of a dense [T, H] partial: the static, skew-proof combine alternative
  body_C{16,64} the engine's moe_post_prefill_body (kernel -> a2a -> owner sum -> ag -> shared expert -> norms)
  roundtrip     the engine's per-layer path: router region -> ids to host -> host tables -> body region (C chosen
                by prefill_capacity), i.e. what one MoE layer costs today
    python -m merlin.serving.ergo.neuron.bench.bench_moe_prefill_c32 [--T 1024,2048] [--iters 10]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time

WORLD, H, I, E, TP, DP = 64, 8192, 4096, 256, 16, 4
E_L = E // WORLD
FS = 8192 // WORLD  # shared expert slice per rank (dense_tp 64)


def _rank(rank, port, args, cores):
    os.setpgrp()
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.compile.native_backend import native_precompile, register
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    world = dist.group.WORLD
    register_mesh(world.group_name, [list(range(WORLD))])
    cells = [list(range(s, s + TP)) for s in range(0, WORLD, TP)]
    tpg = None
    for cell in cells:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            register_mesh(pg.group_name, cells)
            tpg = pg
    dcells = [[tp + TP * g_ for g_ in range(DP)] for tp in range(TP)]
    dpg = None
    for cell in dcells:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            register_mesh(pg.group_name, dcells)
            dpg = pg
    be = register()
    comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    MD.build_kernels()
    dev = torch.device("neuron:0")
    sync = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731
    out = open(os.path.join(args.out, "rows.jsonl"), "a") if rank == 0 else None

    def emit(**r):
        if rank == 0:
            print("ROW " + json.dumps(r), flush=True)
            out.write(json.dumps(r) + "\n")
            out.flush()

    a2a = lambda t, name: fc.all_to_all_single(t.contiguous(), None, None, world)  # noqa: E731
    ag = lambda t, name: fc.all_gather_tensor(t.contiguous(), 0, tpg)  # noqa: E731
    red = lambda t: fc.all_gather_tensor(fc.reduce_scatter_tensor(t.contiguous(), "sum", 0, world), 0, tpg)  # noqa: E731
    #   (the engine's Coll.red at attn_dp > 1: world reduce-scatter, then all-gather over the group's TP ranks)
    g = torch.Generator().manual_seed(7)
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, H, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
    gate = (torch.randn(H, E, generator=g) * 0.02).to(torch.bfloat16)
    L = MD.ep_layer_weights(up, up_s, down, dn_s, nw, gate, torch.zeros(E), list(range(E_L)))
    L["local"] = torch.arange(rank * E_L, (rank + 1) * E_L)
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    sh_up_T = (0.02 * torch.randn(FS, H, generator=g)).to(torch.bfloat16).to(dev)
    sh_down = (0.02 * torch.randn(FS, H, generator=g)).to(torch.bfloat16).to(dev)
    n = {k: torch.ones(H).to(dev) for k in ("shared_norm", "post_ffn_norm", "ffn_norm", "post_attention_norm")}
    n["post_ffn_residual"] = torch.zeros(H).to(dev)
    n["post_attention_residual"] = torch.zeros(H).to(dev)
    n["router_bias"] = torch.zeros(E).to(dev)

    def timed(name, fn, mk, precompile=True, **meta):
        try:
            sync()
            if rank == 0 and precompile:
                t0 = time.time()
                with native_precompile():
                    fn(*mk())
                meta["compile_s"] = round(time.time() - t0, 1)
            sync()
            args_ = mk()
            o = fn(*args_)
            (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)[:1].cpu()
            ts = []
            for _ in range(3):
                sync()
                t0 = time.perf_counter()
                for _ in range(args.iters):
                    o = fn(*args_)
                (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)[:1].cpu()
                ts.append((time.perf_counter() - t0) * 1e3 / args.iters)
            emit(case=name, ms=round(statistics.median(ts), 3), **meta)
        except Exception as e:  # noqa: BLE001
            emit(case=name, error=repr(e)[-300:], **meta)

    # j172 case first: prefill-B1-n128 (T 512 gathered, only DP group 0 has real rows, all one token -> the same 8
    # experts; pad rows spread), the fill region COLD on all 64 ranks at once (no precompile), static W / C
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    T, R = 512, 128
    q = torch.arange(T)
    owner = (q // R) * TP + (q % R) % TP
    n_own = -(-R // TP)
    own = (rank // TP) * R + torch.arange(rank % TP, R, TP)
    perm = torch.tensor([(j % TP) * n_own + j // TP for j in range(R)]).to(dev)
    ids = torch.tensor([3, 4, 9, 70, 71, 72, 140, 200]).repeat(T, 1)
    pads = torch.arange(R, T)
    ids[pads] = ((pads.view(-1, 1) * 8 + torch.arange(8).view(1, 8)) % E)
    if args.bisect and args.bisect.endswith(("_spread", "_allreal")):
        ids = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8]
    w8 = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    if not (args.bisect and args.bisect.endswith("_allreal")):  # _allreal: every DP group has real rows
        w8[pads] = 0.0
    Wb, Cb = prefill_capacity_static(T, E_L, WORLD, n_own)
    t = MD.prefill_tables_host(ids, w8, owner, own, L["local"].cpu(), rank, WORLD, Wb, Cb)
    ovf = bool(t.pop("overflow"))
    tdb = {k: v.to(dev) for k, v in t.items()}
    hb = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    xb = torch.randn(R, H, generator=g).to(dev)
    tb_ = dict(item_e=tdb["item_e"], item_src=tdb["item_src"], n_items=tdb["n_items"])
    a2_ = dict(slot_dst=tdb["slot_dst"], gidx=tdb["gidx"], w_own=tdb["w_own"])
    bodyb = comp(lambda x_, h_: NO.moe_post_prefill_body(x_, h_, L, tb_, a2_, perm, sh_up_T, sh_down, n, world=WORLD,
                                                         C=Cb, a2a=a2a, ag=ag, red=red, own_group="attn_tp"))
    if args.bisect:  # one case of the j172 hang bisection (fresh processes per case, see main)
        case = args.bisect.replace("_spread", "").replace("_allreal", "")
        meta = dict(T=T, W=Wb, C=Cb, overflow=ovf, routing=args.bisect.split("_")[1] if "_" in args.bisect else "skewed",
                    n_items=[int(v) for v in t["n_items"].view(-1)] if rank == 0 else None)

        def kern_(h_, mode="send"):
            xa = torch.cat([h_, h_.new_zeros(1, H)])
            if mode == "dense":
                return MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"],
                                                 tdb["item_e"], tdb["item_src"], tdb["n_items"],
                                                 dn_qb=bool(L.get("lr")), slot_w=slot_w_d)
            return MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tdb["item_e"],
                                             tdb["item_src"], tdb["n_items"], tdb["slot_dst"], send_rows=WORLD * Cb,
                                             dn_qb=bool(L.get("lr")))
        from merlin.serving.ergo.neuron.ops import moe as M_
        slot_w_d = M_.ep_prefill_tables(ids, w8, L["local"].cpu(), Wb)["slot_w"].view(Wb, 128).to(dev)
        sbuf = torch.randn(WORLD * Cb, H, generator=g).to(torch.bfloat16).to(dev)
        fns = {
            "kern": (comp(lambda h_: kern_(h_)), lambda: (hb,)),
            "kerndense": (comp(lambda h_: kern_(h_, "dense")), lambda: (hb,)),
            "kerna2a": (comp(lambda h_: a2a(kern_(h_)[:WORLD * Cb], "") * 1), lambda: (hb,)),
            "a2aosum": (comp(lambda s_: MD._kern("owner_sum")[2](a2a(s_, ""), a2_["gidx"], a2_["w_own"])),
                        lambda: (sbuf,)),
            "body": (bodyb, lambda: (xb, hb)),
            "dense": (pre2b_fn := None, None),
        }
        if case == "dense":
            from merlin.serving.ergo.neuron.engine.moe_kl import moe_prefill_dense_body
            gath0 = lambda t_: fc.all_gather_tensor(t_.contiguous(), 0, dpg)  # noqa: E731
            xr = torch.randn(R, H, generator=g).to(dev)
            rmb = torch.ones(R, 1).to(dev)
            fns["dense"] = (comp(lambda x_, a_: moe_prefill_dense_body(
                x_, a_, n, gate.to(dev), rmb, L, sh_up_T, sh_down, top_k=8, scaling=2.828, W=Wb, gath=gath0,
                red=red)), lambda: (xr, xr))
        f_, mk_ = fns[case]
        t0c = time.time()
        timed("bisect_" + args.bisect, f_, mk_, precompile=True, **meta)
        emit(case="bisect_" + args.bisect + "_wall_s", s=round(time.time() - t0c, 1))
        sync()
        return
    t0c = time.time()
    timed("b1n128_body_cold", bodyb, lambda: (xb, hb), precompile=False, T=T, W=Wb, C=Cb, overflow=ovf)
    emit(case="b1n128_body_cold_wall_s", s=round(time.time() - t0c, 1))
    from merlin.serving.ergo.neuron.engine.moe_kl import moe_prefill_dense_body
    dcells0 = [[tp + TP * g_ for g_ in range(DP)] for tp in range(TP)]  # (dpg built above)
    gath0 = lambda t_: fc.all_gather_tensor(t_.contiguous(), 0, dpg)  # noqa: E731
    xr = torch.randn(R, H, generator=g).to(dev)
    rmb = torch.ones(R, 1).to(dev)
    pre2b = comp(lambda x_, a_: moe_prefill_dense_body(x_, a_, n, gate.to(dev), rmb, L, sh_up_T, sh_down, top_k=8,
                                                       scaling=2.828, W=Wb, gath=gath0, red=red))
    timed("b1n128_dense_cold", pre2b, lambda: (xr, xr), precompile=False, T=T, W=Wb)
    for T in [int(v) for v in args.T.split(",")]:
        R = T // DP
        q = torch.arange(T)
        owner = (q // R) * TP + (q % R) % TP
        grp_, t_idx = rank // TP, rank % TP
        n_own = -(-R // TP)
        own = grp_ * R + torch.arange(t_idx, R, TP)
        own = torch.cat([own, own.new_full((n_own - own.numel(),), grp_ * R)])
        perm = torch.tensor([(j % TP) * n_own + j // TP for j in range(R)]).to(dev)
        hd = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
        xd = torch.randn(R, H, generator=g).to(dev)
        for routing in ("spread", "skewed"):
            if routing == "spread":
                ids = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8]
            else:
                ids = torch.tensor([3, 4, 9, 70, 71, 72, 140, 200]).repeat(T, 1)
            w8 = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
            W, Cneed = MD.prefill_capacity(ids, owner, E_L, WORLD, n_own)
            meta = dict(T=T, routing=routing, W=W, C_needed=Cneed)
            tabs = {}
            for C in (16, 64):
                t = MD.prefill_tables_host(ids, w8, owner, own, L["local"].cpu(), rank, WORLD, W, C)
                ovf = bool(t.pop("overflow"))
                tabs[C] = ({k: v.to(dev) for k, v in t.items()}, ovf)
            td = tabs[64][0]

            def kern(h_, C=64, td=td):
                xa = torch.cat([h_, h_.new_zeros(1, H)])
                return MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], td["item_e"],
                                                 td["item_src"], td["n_items"], td["slot_dst"], send_rows=WORLD * C,
                                                 dn_qb=bool(L.get("lr")))
            timed("kern", comp(kern), lambda: (hd,), **meta)
            for C in (8, 16, 64):
                sb = torch.randn(WORLD * C, H, generator=g).to(torch.bfloat16).to(dev)
                timed(f"a2a_C{C}", comp(lambda s: a2a(s, "") * 1), lambda sb=sb: (sb,), **meta)
            recv = torch.randn(WORLD * 64, H, generator=g).to(torch.bfloat16).to(dev)
            timed("osum", comp(lambda r_: MD._kern("owner_sum")[2](r_, td["gidx"], td["w_own"])), lambda: (recv,),
                  **meta)
            ownr = torch.randn(n_own, H, generator=g).to(dev)
            timed("agperm", comp(lambda o_: ag(o_, "").index_select(0, perm)), lambda: (ownr,), **meta)
            dense = torch.randn(T, H, generator=g).to(dev)
            timed("rs_bf16", comp(lambda d_: fc.reduce_scatter_tensor(d_.to(torch.bfloat16), "sum", 0, world) * 1),
                  lambda: (dense,), **meta)
            timed("rs_f32", comp(lambda d_: fc.reduce_scatter_tensor(d_, "sum", 0, world) * 1), lambda: (dense,),
                  **meta)
            for C in (16, 64):
                tdc, ovf = tabs[C]
                tb = dict(item_e=tdc["item_e"], item_src=tdc["item_src"], n_items=tdc["n_items"])
                a2 = dict(slot_dst=tdc["slot_dst"], gidx=tdc["gidx"], w_own=tdc["w_own"])
                body = comp(lambda x_, h_, tb=tb, a2=a2, C=C: NO.moe_post_prefill_body(
                    x_, h_, L, tb, a2, perm, sh_up_T, sh_down, n, world=WORLD, C=C, a2a=a2a, ag=ag, red=red,
                    own_group="attn_tp"))
                timed(f"body_C{C}", body, lambda: (xd, hd), overflow=ovf, **meta)
            # the engine's per-layer round trip today: router region -> host -> tables -> body region
            router = comp(lambda h_: torch.topk(torch.sigmoid(h_.float() @ gate.to(dev).float()), 8, dim=-1))
            bodies = {}

            def roundtrip(h_, x_):
                v, i8 = router(h_)
                ids_h = i8.cpu()  # host sync (the routing for the host tables)
                w_h = (v / v.sum(-1, keepdim=True) * 2.828).to(torch.bfloat16).float().cpu()
                W_, C_ = MD.prefill_capacity(ids_h, owner, E_L, WORLD, n_own)
                t = MD.prefill_tables_host(ids_h, w_h, owner, own, L["local"].cpu(), rank, WORLD, W_, C_)
                t.pop("overflow")
                t = {k: v_.to(dev) for k, v_ in t.items()}
                key = (W_, C_)
                if key not in bodies:
                    bodies[key] = comp(lambda x2, h2, tb, a2, C=C_: NO.moe_post_prefill_body(
                        x2, h2, L, tb, a2, perm, sh_up_T, sh_down, n, world=WORLD, C=C, a2a=a2a, ag=ag, red=red,
                        own_group="attn_tp"))
                tb = dict(item_e=t["item_e"], item_src=t["item_src"], n_items=t["n_items"])
                a2 = dict(slot_dst=t["slot_dst"], gidx=t["gidx"], w_own=t["w_own"])
                return bodies[key](x_, h_, tb, a2)
            if routing == "spread":
                timed("roundtrip", roundtrip, lambda: (hd, xd), precompile=False, **meta)
            # the whole layer in one region with the tables on device (moe_prefill=nki1), static worst-case W / C
            from merlin.serving.ergo.neuron.engine.moe_kl import moe_prefill_region_body, prefill_capacity_static
            Ws, Cs = prefill_capacity_static(T, E_L, WORLD, n_own)
            gath = lambda t_: fc.all_gather_tensor(t_.contiguous(), 0, dpg)  # noqa: E731
            consts = dict(own=own.to(dev), own_valid=(torch.arange(n_own) < own.numel()).float().to(dev),
                          owner=owner.to(dev), rank_t=torch.tensor(rank, device=dev))
            xa_ = torch.randn(R, H, generator=g).to(dev)
            aa_ = torch.randn(R, H, generator=g).to(dev)
            rm_ = torch.ones(R, 1).to(dev)
            if routing == "skewed":  # make the router pick the same 8 experts for every row
                gsk = torch.zeros(H, E, dtype=torch.bfloat16)
                n_sk = dict(n, router_bias=torch.full((E,), -10.0).index_fill(0, ids[0], 10.0).to(dev))
            else:
                gsk, n_sk = gate, n
            gd = gsk.to(dev)
            pre1 = comp(lambda x_, a_: moe_prefill_region_body(
                x_, a_, n_sk, gd, rm_, L, consts["own"], consts["own_valid"], consts["owner"], perm, consts["rank_t"],
                sh_up_T, sh_down, top_k=8, scaling=2.828, world=WORLD, W=Ws, C=Cs, gath=gath, a2a=a2a, ag=ag,
                red=red, own_group="attn_tp"))
            timed("one_region_dev_tables", pre1, lambda: (xa_, aa_), W_static=Ws, C_static=Cs, **meta)
            # nki2: one region, device work tables, dense combine riding the shared expert's world reduction
            from merlin.serving.ergo.neuron.engine.moe_kl import moe_prefill_dense_body
            pre2 = comp(lambda x_, a_: moe_prefill_dense_body(
                x_, a_, n_sk, gd, rm_, L, sh_up_T, sh_down, top_k=8, scaling=2.828, W=Ws, gath=gath, red=red))
            timed("one_region_dense", pre2, lambda: (xa_, aa_), W_static=Ws, **meta)
    sync()


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="1024,2048")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--bisect", default="", help="comma list of j172 bisection cases, each in fresh processes: "
                    "kern kerndense kerna2a a2aosum body dense (+ _spread for spread routing)")
    ap.add_argument("--budget", type=float, default=420)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_c32"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    cores = sorted(int(c) for c in vis.split(",") if c.strip())[:WORLD]
    assert len(cores) == WORLD, vis
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    if args.bisect:  # one fresh set of 64 rank processes per case, wall budget each (a hung case is killed)
        import signal
        for case in args.bisect.split(","):
            a1 = argparse.Namespace(**{**vars(args), "bisect": case})
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            ps = [ctx.Process(target=_rank, args=(r, port, a1, cores)) for r in range(WORLD)]
            for p in ps:
                p.start()
            t0 = time.time()
            while any(p.exitcode is None for p in ps) and time.time() - t0 < args.budget:
                time.sleep(2)
                if any(p.exitcode not in (None, 0) for p in ps):
                    break
            st = "ok" if all(p.exitcode == 0 for p in ps) else (
                "error" if any(p.exitcode not in (None, 0) for p in ps) else "timeout")
            for p in ps:
                if p.exitcode is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for p in ps:
                p.join(timeout=30)
            r = dict(case="bisect_" + case, status=st, wall_s=round(time.time() - t0, 1))
            print("ROW " + json.dumps(r), flush=True)
            with open(os.path.join(args.out, "rows.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
            time.sleep(10)
        sys.exit(0)
    procs = [ctx.Process(target=_rank, args=(r, port, args, cores)) for r in range(WORLD)]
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
                    for q_ in procs:
                        q_.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
