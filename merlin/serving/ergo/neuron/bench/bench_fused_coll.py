"""Decode layer time with vs without fusing the collectives into the attention region, 64 ranks, v1 rank maps
(TP16 = 16 consecutive cores, CP4 = {i, i+16, i+32, i+48}).

    python -m merlin.serving.ergo.neuron.bench.bench_fused_coll --out DIR [--layers 4]

Per case, a stack of L layers is compiled in three forms and timed on every rank (synced wall clock, interleaved,
central-half mean over --iters; per-layer = region time / L):
  split  attention kernel region, then each collective in its own region (one launch per op, as a non-fused engine)
  one    attention kernel + torch functional collectives in ONE region per layer stack
  nki    as "one" but the collectives are NKI kernels (nki.collectives) instead of torch functional collectives
         (local layer only)
Cases (per rank shapes):
  local_c1 / local_c8   local layer: fused nkilib block (tq 4 = TP16), B 1 / 8; o-proj partial [B, 8192] bf16
                        all-reduced over TP16
  global_c1 / global_c8 global layer at TP16 x CP4: decode_gather over the rank's context stripe (tq 4, ctx/rank 64k),
                        partial (o, m, l) all-gathered over CP4 + merged, o-proj (torch), TP16 all-reduce
Rank 0 writes one JSONL row per (case, form): {case, form, layers, region_ms, per_layer_ms, ok, err?}.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import time
import traceback

KB = 1024


def maps(world):
    tp16 = [list(range(16 * g, 16 * g + 16)) for g in range(world // 16)]
    cp4 = [[i + 16 * k for k in range(world // 16)] for i in range(16)]
    return {"tp16": tp16, "cp4": cp4}


def _mid(v):
    v = sorted(v)
    q = len(v) // 4
    return statistics.mean(v[q:len(v) - q])


def main_rank(rank, world, args):
    import nki
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode as AD
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    from merlin.serving.ergo.neuron.ops import attn_ref as R

    mp = maps(world)
    groups, cells = {}, {}
    for name, mesh in mp.items():
        for cell in mesh:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, mesh)
                groups[name], cells[name] = pg, cell
    dev = rt.device(0)
    g = torch.Generator().manual_seed(rank)
    tq = 4
    W = R.shard_weights(*R.random_layer_weights(seed=0), 16, rank % 16)
    Wd = {k: getattr(W, k).to(dev) for k in ("W_qkv", "W_out")}
    L = args.layers

    # NKI all-reduce kernel over the rank's TP16 cell (replica group of all TP16 cells)
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl

    tp16_groups = mp["tp16"]

    def nki_allreduce(x):
        src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.private_hbm, name="src")
        dst = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.private_hbm, name="dst")
        out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=src, src=x)
        ncc.all_reduce(dsts=[dst], srcs=[src], op=nl.add, replica_group=ncc.ReplicaGroup(tp16_groups))
        nisa.dma_copy(dst=out, src=dst)
        return out

    ar_nki = wrap_nki(nki.jit(nki_allreduce))
    rows = []

    def run(case, form, fn_list):
        """fn_list: callables run in sequence per timed call (each one region)."""
        if form not in args.forms.split(","):
            return
        rec = dict(case=case, form=form, layers=L)
        try:
            for f in fn_list:
                rt.wait(f())
            for _ in range(3):
                for f in fn_list:
                    out = f()
                rt.wait(out)
            lat = []
            for _ in range(args.iters):
                dist.all_reduce(torch.zeros(1))  # CPU barrier: start together
                t0 = time.perf_counter()
                for f in fn_list:
                    out = f()
                rt.wait(out)
                lat.append((time.perf_counter() - t0) * 1e3)
            rec["region_ms"] = _mid(lat)
            rec["per_layer_ms"] = rec["region_ms"] / L
            # steady state: K back-to-back calls (no barrier inside), the engine's decode loop
            Kp = args.pipe
            pl = []
            for _ in range(3):
                dist.all_reduce(torch.zeros(1))
                t0 = time.perf_counter()
                for i in range(Kp):
                    for f in fn_list:
                        out = f()
                    if i % 2 == 1:  # bounded in-flight depth (the runtime queue holds ~256 launches)
                        rt.wait(out)
                rt.wait(out)
                pl.append((time.perf_counter() - t0) * 1e3 / Kp)
            rec["pipe_region_ms"] = min(pl)
            rec["pipe_per_layer_ms"] = rec["pipe_region_ms"] / L
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, err=f"{type(e).__name__}: {e}"[-500:], tb=traceback.format_exc()[-1500:])
        dist.all_reduce(torch.zeros(1))
        if rank == 0:
            print("ROW " + json.dumps(rec), flush=True)
            with open(os.path.join(args.out, "fused_coll.jsonl"), "a") as fo:
                fo.write(json.dumps(rec) + "\n")

    # ---------------- local layer: fused block + TP16 all-reduce
    for B in ((1, 8) if "local" in args.cases else ()):
        case = f"local_c{B}"
        P = B * R.RING + 1
        K = torch.zeros(P, R.PAGE, R.D, dtype=torch.bfloat16)
        table = torch.arange(B * R.RING, dtype=torch.int32).reshape(B, R.RING)
        pos = torch.tensor([100_000 + 37 * b for b in range(B)])
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        args_ = AD.decode_args(x, W, K, K.clone(), table, pos, True)
        da = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in args_.items()}
        kern = wrap_nki(nki.jit(AD.decode_kernel_local))
        tp = groups["tp16"]

        def layer_attn(X, da=da, kern=kern, B=B):
            out, _, _ = kern[2](**dict(da, X=X.reshape(B, 1, R.H)))
            return out.reshape(B, R.H)

        def stack(X, coll, da=da, B=B):
            for _ in range(L):
                y = layer_attn(X)
                if coll == "fc":
                    y = fc.all_reduce(y, "sum", tp)
                elif coll == "nki":
                    y = ar_nki[2](y)
                X = (X.float() + y.float() * 1e-3).to(torch.bfloat16)
            return X

        X0 = x.to(dev)
        f_one = rt.compile(lambda X: stack(X, "fc"))
        f_nki = rt.compile(lambda X: stack(X, "nki"))
        f_attn1 = rt.compile(lambda X: layer_attn(X))
        f_ar = rt.compile(lambda y: fc.all_reduce(y, "sum", tp))
        f_res = rt.compile(lambda X, y: (X.float() + y.float() * 1e-3).to(torch.bfloat16))

        def split():
            X = X0
            for _ in range(L):
                y = f_attn1(X)
                y = f_ar(y)
                X = f_res(X, y)
            return X

        f_attn_only = rt.compile(lambda X: stack(X, None))
        run(case, "attn_only", [lambda: f_attn_only(X0)])
        run(case, "split", [split])
        run(case, "one", [lambda: f_one(X0)])
        run(case, "nki", [lambda: f_nki(X0)])

    # ---------------- global layer at TP16 x CP4: gather partial + CP4 all-gather merge + o-proj + TP16 all-reduce
    cp = groups["cp4"]
    tp = groups["tp16"]
    c = len(cells["cp4"])
    crank = cells["cp4"].index(rank)
    for B in ((1, 8) if "global" in args.cases else ()):
        case = f"global_c{B}"
        ctx_rank = 64 * KB
        n = ctx_rank // R.PAGE
        P = min(B * n, 16384) + 1
        Kp = (torch.randn(P, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        Vp = (torch.randn(P, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        table = (torch.arange(B * n, dtype=torch.int32) % (P - 1)).reshape(B, n)
        lens = torch.full((B,), ctx_rank - 3)
        ga = DL.gather_args(torch.zeros(B, tq, R.D), Kp, Vp, table, lens, n)
        gd = {k: v.to(dev) for k, v in ga.items() if isinstance(v, torch.Tensor)}
        gk = wrap_nki(nki.jit(DL.decode_gather_kernel))
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)

        def head(X, B=B):
            y = (X @ Wd["W_qkv"]).view(B, tq + 2, R.D).float()
            q = y[:, :tq]
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + R.EPS)
            return (q * R.SCALE).reshape(B * tq, R.D).t().contiguous().to(torch.bfloat16)

        def attn(qT, gd=gd, gk=gk):
            return gk[2](qT=qT, K=gd["K"], V=gd["V"], pagesT=gd["pagesT"], lens=gd["lens"])

        def local_merge(o, m, l_, B=B):
            parts = [(o[p], m[p].reshape(B, tq), l_.reshape(2, B, tq)[p]) for p in range(2)]
            return parts

        def cp_merge_fc(o, m, l_, B=B):
            # pack the rank's 2 program partials, all-gather over CP4, merge all 2c partials
            pk = torch.cat([o.reshape(2, B * tq * R.D), m.reshape(2, B * tq), l_.reshape(2, B * tq)], 1)
            allp = fc.all_gather_tensor(pk.contiguous(), 0, cp).reshape(2 * c, -1)
            parts = [(allp[i, :B * tq * R.D].reshape(B, tq, R.D), allp[i, B * tq * R.D:B * tq * (R.D + 1)]
                      .reshape(B, tq), allp[i, B * tq * (R.D + 1):].reshape(B, tq)) for i in range(2 * c)]
            return CP.merge(parts)

        def tail(att, B=B):
            return att.reshape(B, tq * R.D).to(torch.bfloat16) @ Wd["W_out"]

        def stack(X, B=B):
            for _ in range(L):
                o, m, l_ = attn(head(X))
                y = tail(cp_merge_fc(o, m, l_))
                y = fc.all_reduce(y, "sum", tp)
                X = (X.float() + y.float() * 1e-3).to(torch.bfloat16)
            return X

        def stack_nocoll(X, B=B):
            for _ in range(L):
                o, m, l_ = attn(head(X))
                y = tail(CP.merge(local_merge(o, m, l_)))
                X = (X.float() + y.float() * 1e-3).to(torch.bfloat16)
            return X

        X0 = x.to(dev)
        f_one = rt.compile(stack)
        f_nocoll = rt.compile(stack_nocoll)
        f_head_attn = rt.compile(lambda X: attn(head(X)))
        f_pack = rt.compile(lambda o, m, l_: torch.cat([o.reshape(2, -1), m.reshape(2, -1), l_.reshape(2, -1)], 1))
        f_ag = rt.compile(lambda pk: fc.all_gather_tensor(pk.contiguous(), 0, cp))

        def unpack_merge_tail(allp, B=B):
            allp = allp.reshape(2 * c, -1)
            parts = [(allp[i, :B * tq * R.D].reshape(B, tq, R.D), allp[i, B * tq * R.D:B * tq * (R.D + 1)]
                      .reshape(B, tq), allp[i, B * tq * (R.D + 1):].reshape(B, tq)) for i in range(2 * c)]
            return tail(CP.merge(parts))

        f_umt = rt.compile(unpack_merge_tail)
        f_ar = rt.compile(lambda y: fc.all_reduce(y, "sum", tp))
        f_res = rt.compile(lambda X, y: (X.float() + y.float() * 1e-3).to(torch.bfloat16))

        def split():
            X = X0
            for _ in range(L):
                o, m, l_ = f_head_attn(X)
                allp = f_ag(f_pack(o, m, l_))
                y = f_ar(f_umt(allp))
                X = f_res(X, y)
            return X

        run(case, "attn_only", [lambda: f_nocoll(X0)])
        run(case, "split", [split])
        run(case, "one", [lambda: f_one(X0)])

    # ---------------- MoE combine: EP decode kernel + its reduction (C32: EP64 tokens all-gathered, world
    # reduce-scatter of the fp32 partial by columns; C1: expert-TP shard I 512, all-reduce over the 8-rank chip-pair
    # cell). Synthetic FP8 experts (E_L 4), all 4 local experts active (C32) / 1 active (C1).
    if "moe" in args.cases:
        from merlin.serving.ergo.neuron.ops import moe, moe_layout
        from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
        from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

        mk = wrap_nki(nki.jit(moe_ep_decode))
        etp_cells = [[32 * h + s + 4 * j for h in range(2) for s in range(4)] for j in range(8)]
        for cell in etp_cells:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, etp_cells)
                groups["etp8"] = pg
        world_pg = dist.group.WORLD
        for case, T, I, n_act in (("moe_c32", 32, 4096, 4), ("moe_c1", 1, 512, 1)):
            E_L, Hd = 4, 8192
            local = torch.tensor([3, 70, 140, 200])
            up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
            up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
            nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
            ka = moe_layout.kernel_args(up, up_s, down, dn_s)
            wd = [t.to(dev) for t in (ka["up"], ka["up_s2t"], ka["down"], dn_s, nw)]
            RC = min(128, min(E_L, 8) * T)
            others = torch.tensor([e for e in range(256) if e not in local.tolist()])
            ids = torch.stack([others[torch.randperm(len(others), generator=g)[:8]] for _ in range(T)])
            ids[:, 0] = local[torch.arange(T) % n_act]
            wts = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
            tb = moe.ep_tables(ids, wts, local, RC=RC)
            targs = [tb[k].to(dev) for k in ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w",
                                             "row_slot")]
            x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
            xa0 = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)]).to(dev)

            def moe_k(xa):
                return mk[2](xa, *wd, *targs, allrows=True)

            def comb(y, case=case, T=T):
                if case == "moe_c32":  # reduce-scatter by columns: rank r keeps columns [128 r, 128 r + 128)
                    yy = y.reshape(T, world, Hd // world).permute(1, 0, 2).reshape(world, T * Hd // world)
                    return fc.reduce_scatter_tensor(yy.contiguous(), "sum", 0, world_pg)
                return fc.all_reduce(y, "sum", groups["etp8"])

            def back(xa, z, T=T):  # feed something back so the layers chain
                return (xa.float() + z.float().sum() * 1e-9).to(torch.bfloat16)

            def stack(xa, coll):
                for _ in range(L):
                    y = moe_k(xa)
                    z = comb(y) if coll else y
                    xa = back(xa, z)
                return xa

            f_one = rt.compile(lambda xa: stack(xa, True))
            f_none = rt.compile(lambda xa: stack(xa, False))
            f_k = rt.compile(moe_k)
            f_c = rt.compile(comb)
            f_b = rt.compile(back)

            def split(xa0=xa0):
                xa = xa0
                for _ in range(L):
                    xa = f_b(xa, f_c(f_k(xa)))
                return xa

            run(case, "kernel_only", [lambda: f_none(xa0)])
            run(case, "split", [split])
            run(case, "one", [lambda: f_one(xa0)])

    # ---------------- whole-step-shaped region: 64 layers (global at (i+1) % 4 == 0), each attention + its
    # collectives, then the MoE kernel + its combine (layer 0's dense MLP replaced by an MoE stand-in)
    if "step" in args.cases:
        from merlin.serving.ergo.neuron.ops import moe, moe_layout
        from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
        from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

        mk = wrap_nki(nki.jit(moe_ep_decode))
        lk = wrap_nki(nki.jit(AD.decode_kernel_local))
        gk = wrap_nki(nki.jit(DL.decode_gather_kernel))
        if "etp8" not in groups:
            etp_cells = [[32 * h + s_ + 4 * j for h in range(2) for s_ in range(4)] for j in range(8)]
            for cell in etp_cells:
                pg = dist.new_group(cell, backend="gloo")
                if rank in cell:
                    register_mesh(pg.group_name, etp_cells)
                    groups["etp8"] = pg
        for shape, B, T, I, n_act in [x_ for x_ in (("step_c1", 1, 1, 512, 1), ("step_c32", 8, 32, 4096, 4))
                                      if x_[0] in args.steps.split(",")]:
            # local attention inputs
            Pl = B * R.RING + 1
            Kl = torch.zeros(Pl, R.PAGE, R.D, dtype=torch.bfloat16)
            tbl = torch.arange(B * R.RING, dtype=torch.int32).reshape(B, R.RING)
            posl = torch.tensor([100_000 + 37 * b for b in range(B)])
            x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
            la = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                  for k, v in AD.decode_args(x, W, Kl, Kl.clone(), tbl, posl, True).items()}
            # global attention inputs (64k per rank)
            n = 64 * KB // R.PAGE
            Pg = min(B * n, 16384) + 1
            Kg = (torch.randn(Pg, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
            tbg = (torch.arange(B * n, dtype=torch.int32) % (Pg - 1)).reshape(B, n)
            ga = DL.gather_args(torch.zeros(B, tq, R.D), Kg, Kg.clone(), tbg, torch.full((B,), 64 * KB - 3), n)
            gd = {k: v.to(dev) for k, v in ga.items() if isinstance(v, torch.Tensor)}
            # MoE inputs
            E_L, Hd = 4, 8192
            local = torch.tensor([3, 70, 140, 200])
            up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
            up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
            nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
            ka = moe_layout.kernel_args(up, up_s, down, dn_s)
            wd = [t.to(dev) for t in (ka["up"], ka["up_s2t"], ka["down"], dn_s, nw)]
            RC = min(128, min(E_L, 8) * T)
            others = torch.tensor([e for e in range(256) if e not in local.tolist()])
            ids = torch.stack([others[torch.randperm(len(others), generator=g)[:8]] for _ in range(T)])
            ids[:, 0] = local[torch.arange(T) % n_act]
            wts = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
            tb = moe.ep_tables(ids, wts, local, RC=RC)
            targs = [tb[k].to(dev) for k in ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w",
                                             "row_slot")]

            def body(X, coll, B=B, T=T, la=la, gd=gd, wd=wd, targs=targs, shape=shape):
                for i in range(64):
                    if (i + 1) % 4:  # local layer
                        y = lk[2](**dict(la, X=X.reshape(B, 1, R.H)))[0].reshape(B, R.H)
                        if coll:
                            y = fc.all_reduce(y, "sum", groups["tp16"])
                    else:  # global layer, CP4 x TP16
                        yq = (X @ Wd["W_qkv"]).view(B, tq + 2, R.D).float()[:, :tq]
                        qT = (yq * R.SCALE).reshape(B * tq, R.D).t().contiguous().to(torch.bfloat16)
                        o, m, l_ = gk[2](qT=qT, K=gd["K"], V=gd["V"], pagesT=gd["pagesT"], lens=gd["lens"])
                        if coll:
                            pk = torch.cat([o.reshape(2, -1), m.reshape(2, -1), l_.reshape(2, -1)], 1)
                            allp = fc.all_gather_tensor(pk.contiguous(), 0, groups["cp4"]).reshape(2 * c, -1)
                        else:
                            allp = torch.cat([o.reshape(2, -1), m.reshape(2, -1), l_.reshape(2, -1)], 1)
                        parts = [(allp[j, :B * tq * R.D].reshape(B, tq, R.D),
                                  allp[j, B * tq * R.D:B * tq * (R.D + 1)].reshape(B, tq),
                                  allp[j, B * tq * (R.D + 1):].reshape(B, tq)) for j in range(allp.shape[0])]
                        y = CP.merge(parts).reshape(B, tq * R.D).to(torch.bfloat16) @ Wd["W_out"]
                        if coll:
                            y = fc.all_reduce(y, "sum", groups["tp16"])
                    X = (X.float() + y.float() * 1e-3).to(torch.bfloat16)
                    # MoE: tokens of all DP groups (C32: all-gather over the 4 TP16 groups = 32 tokens)
                    if shape == "step_c32":
                        xt = (fc.all_gather_tensor(X.contiguous(), 0, groups["cp4"]) if coll else X.repeat(4, 1))
                        xt = xt.reshape(T, R.H)
                    else:
                        xt = X
                    xa = torch.cat([xt, xt.new_zeros(1, R.H)])
                    ym = mk[2](xa, *wd, *targs, allrows=True).reshape(T, Hd)
                    if coll:
                        if shape == "step_c32":
                            yy = ym.reshape(T, world, Hd // world).permute(1, 0, 2).reshape(world, T * Hd // world)
                            ym = fc.reduce_scatter_tensor(yy.contiguous(), "sum", 0, dist.group.WORLD)
                        else:
                            ym = fc.all_reduce(ym, "sum", groups["etp8"])
                    X = (X.float() + ym.float().sum() * 1e-9).to(torch.bfloat16)
                return X

            X0 = x.to(dev)
            f_one = rt.compile(lambda X: body(X, True))
            f_none = rt.compile(lambda X: body(X, False))
            run(shape, "kernel_only", [lambda: f_none(X0)])
            run(shape, "one", [lambda: f_one(X0)])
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
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--pipe", type=int, default=20)
    ap.add_argument("--cases", default="local,global,moe")
    ap.add_argument("--forms", default="attn_only,kernel_only,split,one,nki")
    ap.add_argument("--steps", default="step_c1,step_c32")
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
