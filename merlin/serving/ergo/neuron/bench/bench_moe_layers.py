"""The engine's MoE layer bodies on 64 ranks with synthetic weights (v1lite-c32 collectives: attention TP16 x DP4,
EP64 whole experts, shared / dense over the world), N layers chained in ONE region (as decode / prefill blocks):
per-layer wall = slope over N; each (case, N) in fresh rank processes with a wall budget (a hang or an allocation
failure does not end the job).
    python -m merlin.serving.ergo.neuron.bench.bench_moe_layers --cases dec_kl:1:1,4,16 ...
case:R:Ns with case in
  dec_kl     moe_decode_kl_body (NKI EP decode, one copy)        dec_torch  ffn_moe_kl_body (torch MoE, the default)
  pre_nki2   moe_prefill_dense_body (fp32)                        pre_nki2b  same with bf16 planes + bf16 reduction
  pre_nki1   moe_prefill_region_body (option A, static C)         pre_torch  ffn_moe_kl_body at prefill rows
  dec_kl2 / dec_klb / dec_klbg: dec_kl with two gathers + fp32 reduction / one gather + bf16 / + shared over attn_tp
  dec_kl1p: dec_kl with one EP kernel pass per 128 gathered rows (ERGO_MOE_DECODE_1PASS; R 16 / 32 = T 64 / 128)
  dec_kl1pb: dec_kl1p + the bf16 [routed | shared] reduction (ERGO_MOE_DEC_RED_BF16; nki2's served reduction dtype)
  c_dec1p: device accuracy of dec_kl1p vs dec_kl (chunked) on the same inputs (bench routing / all tokens on 8 experts)
  d_null / d_gath2 / d_gath1 / d_router / d_rk / d_rk0 / d_shared / d_shared16 / d_red2 / d_red2b / d_red1b: the
  decode layer's pieces (floor, gathers, fused router, router + EP kernel with / without items, shared, reduction)
  p_route / p_tables / p_kern / p_kernb / p_shared / p_red / p_redb: nki2's pieces alone (router region part,
  device tables, dense kernel fp32 / bf16 planes, shared expert, [T, 2H] reduction fp32 / bf16)
R = rows per DP group (decode C1 B1: 1, C32: 8; prefill SP: 1024).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import sys
import time

WORLD = 64


def _rank(rank, port, case, R, N, args, cores):
    os.setpgrp()
    case_full = case
    case, _, kx_ = case.partition("+")  # case+key=val,...: EP decode kernel kwargs over the case's (d_rk* cases)
    XKW = {k_: int(v_) for k_, v_ in (i_.split("=") for i_ in kx_.split(",") if "=" in i_)}  # (bare words: flags)
    if case.endswith("g"):
        os.environ["ERGO_SHARED_GROUP"] = "1"
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    import torch
    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.compile.native_backend import native_precompile, register
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    from merlin.serving.ergo.neuron.engine import moe_kl as MK
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    etp = case.startswith("dec_etp")  # C1 EP8 x ETP8 (v1lite-c1): 32 experts per EP cell, I / 8 slices per rank
    lay = PRESETS["v1lite-c1" if etp else "v1lite-c32"]
    if case.startswith("dec_etp4"):  # intra-chip EP16 x ETP4: the moe_tp group = the 4 cores of one chip (linear)
        from dataclasses import replace as _rp
        lay = _rp(PRESETS["v1lite-c32"], name="ep16etp4", moe_ep=16, moe_tp=4, moe_cells="linear")
    coll = NO.make_coll(lay, rank)
    be = register()
    comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    MD.build_kernels()
    dev = torch.device("neuron:0")
    sync = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731
    H, I, E, E_L, FS = 8192, 4096, 256, 4, 8192 // 64
    g = torch.Generator().manual_seed(11)
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    us, ds = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, H, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
    gate = (torch.randn(H, E, generator=g) * 0.02).to(torch.bfloat16)
    L = MD.ep_layer_weights(up, us, down, ds, nw, gate, torch.zeros(E), list(range(E_L)))
    L["local"] = torch.arange(rank * E_L, (rank + 1) * E_L)
    if etp:
        from merlin.serving.ergo.neuron.engine import moe_etp as MEt
        ep_, _ = lay.moe_coords(rank)
        E_C, I_l = E // lay.moe_ep, I // lay.moe_tp
        g2 = torch.Generator().manual_seed(12 + rank)
        Le = MEt.etp_layer_weights(rand_fp8(g2, E_C, H, I_l), rand_pow2(g2, E_C, I_l, lo=-14, hi=-10),
                                   rand_fp8(g2, E_C, I_l, H), rand_pow2(g2, E_C, H, lo=-12, hi=-8),
                                   1 + 0.1 * torch.randn(E_C, H, generator=g2), gate, torch.zeros(E),
                                   list(range(ep_ * E_C, (ep_ + 1) * E_C)), dev)
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    n = {k: torch.ones(H).to(dev) for k in ("shared_norm", "post_ffn_norm", "ffn_norm", "post_attention_norm")}
    n["post_ffn_residual"] = torch.zeros(H).to(dev)
    n["post_attention_residual"] = torch.zeros(H).to(dev)
    n["router_bias"] = torch.zeros(E).to(dev)
    gd = gate.to(dev)
    sh_up_T = (0.02 * torch.randn(FS, H, generator=g)).to(torch.bfloat16).to(dev)
    sh_down = (0.02 * torch.randn(FS, H, generator=g)).to(torch.bfloat16).to(dev)
    rm_ = torch.ones(R, 1)
    if (case.startswith("dec_") or case.startswith("d_")) and args.real1:
        rm_[1:] = 0.0  # C1-like: one real row per group, the rest padding
    if (case.startswith("dec_") or case.startswith("d_")) and args.c1rows:
        rm_[:] = 0.0  # DSPARK verify at C1: c1rows real rows, all in DP group 0
        if lay.attn_coords(rank)[0] == 0:
            rm_[:args.c1rows] = 1.0
    if (case.startswith("dec_") or case.startswith("d_")) and args.c1:
        rm_[:] = 0.0  # C1: ONE real row in the whole step (DP group 0's first row)
        if lay.attn_coords(rank)[0] == 0:
            rm_[0] = 1.0
    rmask = rm_.to(dev)
    e0 = torch.tensor(rank * E_L, device=dev)
    kw = dict(top_k=8, scaling=8 ** 0.5)

    class Ops:  # the bits of NeuronOps the prefill helpers read
        pass
    ops = Ops()
    ops.layout, ops.dp, ops.rank, ops.g, ops.e_per, ops.dev = lay, lay.attn_dp, rank, lay.attn_coords(rank)[0], E_L, dev

    T = lay.attn_dp * R
    zt = torch.zeros(1).to(dev)  # runtime zero: pieces depend on x without changing it (not foldable)
    tp_idx = torch.tensor([lay.attn_coords(rank)[2]], dtype=torch.long).to(dev)  # (index inputs: rank-uniform graphs)
    g_idx = torch.tensor([lay.attn_coords(rank)[0]], dtype=torch.long).to(dev)
    W_, _ = MK.prefill_capacity_static(T, E_L, WORLD, 1)
    W_ += 0 if MK.PREFILL_XPF else 2  # (the q_kernpf case's x-row prefetch reads 2 rows past the items)
    ids_f = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8].to(torch.int32).to(dev)
    w_f = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float().to(dev)
    from merlin.serving.ergo.neuron.ops import moe as M_
    tf = M_.prefill_tables_dev(ids_f.cpu(), w_f.cpu(), None, None, None, L["local"].cpu(), 0, 1, W_, 0, det=MK.PREFILL_DET)
    tf = {k: v.to(dev) for k, v in tf.items()}

    hg = (torch.randn(T, H, generator=g) * 0.1).to(torch.bfloat16).to(dev)  # pre-gathered rows (q_* pieces)
    sh_up16 = (0.02 * torch.randn(512, H, generator=g)).to(torch.bfloat16).to(dev)  # TP16 shared slice (I 8192/16)
    sh_dn16 = (0.02 * torch.randn(512, H, generator=g)).to(torch.bfloat16).to(dev)
    import torch.distributed._functional_collectives as fc
    bh_ = torch.zeros(E)
    bh_[rank * E_L:rank * E_L + 2] = 10.0  # this rank's first 2 experts win every row's top-8
    bias_hot = M_.router_bias_rep(bh_).to(dev)
    bias_n = {}
    for nh_ in (1, 3, 4):  # n hot local experts -> n items on this rank (d_rk1 / d_rk3 / d_rk4)
        b_ = torch.zeros(E)
        b_[rank * E_L:rank * E_L + nh_] = 10.0
        bias_n[nh_] = M_.router_bias_rep(b_).to(dev)

    LONE_MAIN = case_full.endswith("+main")  # c_lon*+main: nki2 with main's (pre-baeeb45) det-table branch
    if LONE_MAIN:
        _orig_tb = M_.prefill_tables_dev
        M_.prefill_tables_dev = lambda *a_, **k_: _orig_tb(*a_, **{**k_, "nozero": True})

    def q_piece(x):
        """nki2's pieces on pre-gathered rows (no all-gather inside), each made x-dependent by a runtime zero."""
        h_ = hg + (zt * x[0:1, 0:1]).to(torch.bfloat16)
        if case == "q_null":  # the per-layer floor of a chained region at these rows
            return x + zt * h_[0:1, 0:1].float()
        if case == "q_gath":  # the DP all-gather of the group's rows alone
            return x + zt * coll.gath(x.to(torch.bfloat16)).float().sum()
        if case == "q_gathw":  # the same rows by a WORLD all-gather of each rank's 1/attn_tp slice of its group's rows
            #                     (the attn_tp ranks hold identical rows; rank order = group-major row order)
            tpn = lay.attn_tp
            sl = x.to(torch.bfloat16).reshape(tpn, -1, H).index_select(0, tp_idx).reshape(-1, H)
            return x + zt * coll.ag(sl, "world").float().sum()
        if case == "q_red2w":  # [T, 2H] reduction as RS(world) + a WORLD all-gather of the 1/64 shards, own rows kept
            both = torch.cat([h_, h_], dim=-1)
            rs = coll.rs(both, "world")
            allr = coll.ag(rs, "world")                                # [T, 2H] summed, every group's rows
            own = allr.reshape(lay.attn_dp, -1, 2 * H).index_select(0, g_idx).reshape(-1, 2 * H)
            return own.float()[:, :H] * 0.5 + x * 0.5
        if case == "q_router_torch":
            sc = torch.sigmoid(h_.float() @ gd.float())
            ids = torch.topk(sc, 8, dim=-1).indices
            return x + zt * ids.sum().float()
        if case == "q_router_nki":
            w8, ids = MD._kern("router_rows")[2](h_, L["gate_b"], L["bias_r"])
            return x + zt * w8.sum()
        if case == "q_tables":
            t = M_.prefill_tables_dev(ids_f + (zt * x[0, 0]).to(torch.int32), w_f, None, None, None, L["local"], 0, 1,
                                      W_, 0, det=MK.PREFILL_DET)
            return x + zt * t["slot_w"].sum()
        if case in ("q_kern", "q_kernsum", "q_kernpf") or case.startswith("q_kernx"):
            pdbg = int(case[len("q_kernx"):]) if case.startswith("q_kernx") else 0  # kernel attribution bits
            pl = MD._kern("ep_prefill")[2](h_, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tf["item_e"],
                                           tf["item_src"], tf["n_items"], dn_qb=bool(L.get("lr")),
                                           slot_w=tf["slot_w"], planes_bf16=True, x_exact=True, dbg=pdbg,
                                           xpf=case == "q_kernpf")
            if case == "q_kernsum":  # + the plane sum to bf16 (the reduction input's routed half)
                pv = pl.view(-1, T + 1, H)
                return x + zt * (pv[0, :T].float() + pv[1, :T].float()).to(torch.bfloat16)[0:1].float().sum()
            return x + zt * pl[0:1].float().sum()
        if case == "q_shared":  # today: all T gathered rows, 128-column slice (dense_tp 64)
            sh = torch.relu((h_ @ sh_up_T.T).float()).square().to(torch.bfloat16) @ sh_down
            return x + zt * sh[0:1].float().sum()
        if case == "q_shared16":  # TP16 within the group: own R rows, 512-column slice, all-reduce over attn_tp
            hl = x.to(torch.bfloat16)
            sh = torch.relu((hl @ sh_up16.T).float()).square().to(torch.bfloat16) @ sh_dn16
            return x + coll.ar(sh, "attn_tp").float() * zt
        if case == "q_red2":  # today's reduction: [T, 2H] bf16 (routed | shared)
            both = torch.cat([h_, h_], dim=-1)
            return coll.red(both).float()[:, :H] * 0.5 + x * 0.5
        if case == "q_red1":  # routed only: [T, H] bf16 (shared reduced within the group instead)
            return coll.red(h_).float() * 0.5 + x * 0.5
        raise KeyError(case)

    def d_piece(x):
        """moe_decode_kl_body's pieces at decode rows (C1 B1: R 1, T 4 gathered rows), each x-dependent."""
        h_ = hg + (zt * x[0:1, 0:1]).to(torch.bfloat16)
        if case == "d_null":  # the per-layer floor of a chained region
            return x + zt * x[0:1, 0:1]
        if case == "d_gath2":  # today: rows and row mask in two all-gathers
            return x + zt * (coll.gath(x.to(torch.bfloat16)).float().sum() + coll.gath(rmask).sum())
        if case == "d_gath1":  # one all-gather of [rows | mask]
            hr = coll.gath(torch.cat([x.to(torch.bfloat16), rmask.to(torch.bfloat16).expand(-1, 32)], dim=1))
            return x + zt * hr.float().sum()
        if case == "d_gathw":  # the same rows by a WORLD all-gather of every rank's rows, the attn_tp-rank-0 copies kept
            pk_ = torch.cat([x.to(torch.bfloat16), rmask.to(torch.bfloat16).expand(-1, 32)], dim=1)
            o_ = coll.ag(pk_, "world").reshape(lay.attn_dp, lay.attn_tp, -1, pk_.shape[1])[:, 0]
            return x + zt * o_.float().sum()
        if case.startswith("d_dma_"):  # weight-stream probe (moe_dma_probe): d_dma_<mode><run KiB>k<ring>[d][p];
            #  mode hw / sp / sw / mix / none, d: expert row picked at run time, p: only rank % 4 == 0 streams (one
            #  LNC2 core per chip); 2 items' bytes (2 x 64 MiB) per call
            import re as _re
            spec = case[len("d_dma_"):]
            sparse = spec.endswith("p")
            spec = spec[:-1] if sparse else spec
            dyn = spec.endswith("d")
            spec = spec[:-1] if dyn else spec
            m_ = _re.match(r"([a-z]+)(\d+)k(\d+)$", spec)
            mode = {"hw": 0, "sp": 1, "sw": 2, "mix": 3, "none": 4}[m_.group(1)]
            if sparse and rank % 4:
                return x + zt * x[0:1, 0:1]
            e_t = (zt * x[0:1, 0:1]).to(torch.int32).reshape(1, 1)
            o = MD._kern("dma_probe")[2](L["up"], L["down"], e_t, run=int(m_.group(2)) * 1024, nr=int(m_.group(3)),
                                         mode=mode, dyn=dyn, reps=2)
            # (a RUNTIME zero keeps the probe live: j439 / j455 / j461 used int bits x 0, which the compiler folds to
            #  0 - the probe kernel was then dead code and cost ~0 us)
            return x + zt * torch.nan_to_num(o.reshape(1, 1).float(), nan=0.0, posinf=0.0, neginf=0.0)
        if case in ("d_keepw", "d_keepwh"):  # device check (lead, j480 c_keep R 1 not bitwise): the EP kernel with the
            #  wide epilogue (scratch outputs kept by consume_scratch "bits" / "rt") vs the plain epilogue (no scratch
            #  outputs), same tables, one region: sqrt(sum d^2 / sum ref^2) over ranks for [bits - plain, rt - plain,
            #  bits - rt]; d_keepwh: 2 hot experts on every rank (else the bench's random routing)
            Tq = h_.shape[0]
            lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
            rmq = torch.ones(Tq, 1, device=dev) + zt
            tb = dict(zip(MK.TABLE_NAMES, MD._kern("router")[2](h_, L["gate_b"], bias_hot if case == "d_keepwh" else
                                                                 L["bias_r"], local_rep=lrep, RC=min(E_L, 8) * Tq,
                                                                 rmask=rmq)))
            xa = torch.cat([h_, h_.new_zeros(1, H)])
            kk = dict(allrows=True, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=2)
            args_ = (xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
                     tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"])
            outs = []
            for mode_ in ("bits", "rt"):
                MD.KEEPALIVE = mode_
                outs.append(MD.consume_scratch(MD._kern("ep_decode")[2](*args_, scratch_out=False, wide_fin=True,
                                                                        **kk)).float())
            MD.KEEPALIVE = "bits"
            plain = MD.consume_scratch(MD._kern("ep_decode")[2](*args_, scratch_out=False, wide_fin=False,
                                                               **kk)).float()
            den = (plain ** 2).sum().reshape(1, 1)
            nums = [((outs[0] - plain) ** 2).sum().reshape(1, 1), ((outs[1] - plain) ** 2).sum().reshape(1, 1),
                    ((outs[0] - outs[1]) ** 2).sum().reshape(1, 1)]
            st = coll.ar(torch.nn.functional.pad(torch.cat(nums + [den], 1), (0, 124)).contiguous(), "world")[0:1, 0:4]
            rel = torch.sqrt(st[:, 0:3] / st[:, 3:4].clamp_min(1e-30))
            return x * 0 + torch.nn.functional.pad(rel, (0, x.shape[1] - 3, 0, x.shape[0] - 1))
        if case in ("d_fu0", "d_fu1"):  # ERGO_MOE_FUSED_EP=2: router + tables + EP in one call, per-program tables,
            #                              x^T reused, ctile 2; 0 items / 1 hot item per rank
            Tq = h_.shape[0]
            lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
            rmq = (torch.zeros if case == "d_fu0" else torch.ones)(Tq, 1, device=dev) + zt
            res = MD._kern("ep_decode_fused")[2](h_.contiguous(), L["gate_b"], bias_n[1], lrep, rmq, L["up"],
                                                 L["up_s2t"], L["down"], L["ds"], L["nw"], RC=min(E_L, 8) * Tq,
                                                 up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=2,
                                                 priv=True)
            return x + zt * MD.consume_scratch(res)[0:1].float().sum()
        nhot = int(case[4]) if case[:4] == "d_rk" and len(case) > 4 and case[4] in "134" else 0  # n hot experts
        sp_rk = bool(nhot) and case.endswith("s")  # ...s: only rank % 4 == 0 has the hot items (one LNC2 core per chip)
        case_ = case[:-1] if sp_rk else case
        cse = case_.replace("d_rk%d" % nhot, "d_rkh", 1) if nhot else case_
        dpf_ = cse.startswith("d_rk") and cse.endswith("p")  # down-ring prefetch behind the up phase
        cp_ = cse[:-1] if dpf_ else cse
        q1c = cp_.startswith(("d_rkhc", "d_rkhcc")) and cp_.endswith("q1")  # ctile + SP-only DMA triggers
        cp_ = cp_[:-2] if q1c else cp_
        dbg = int(cp_.split("x")[1]) if cp_.startswith(("d_rk0x", "d_rkhx", "d_rkhfx")) else 0  # kernel bits
        cs = cp_.split("x")[0] if dbg or cp_.endswith("x0") else cp_
        f8 = cs in ("d_rk0f", "d_rkhf")  # E4M3 activations in the EP kernel
        nw_ = cp_ in ("d_rk0n", "d_rkhn")  # the plain [RC, H/2] epilogue (wide_fin=False)
        dq_ = 1 if (cp_.endswith("q1") or q1c) else 0  # weight DMA triggers on SP only
        cc_ = cp_.startswith("d_rkhcc")  # ctile by output chunk (ctc)
        cp_ = cp_.replace("d_rkhcc", "d_rkhc")
        ct_ = int(cp_[-1]) if cp_[:-1] in ("d_rk0c", "d_rkhc") else (2 if nhot else 1)  # column tiling (ctile;
        #                                                       the n-hot cases run today's default, 2)
        cs = cp_[:-2] if cp_[:-1] in ("d_rk0c", "d_rkhc") else cs  # d_rk0c4 -> d_rk0, d_rkhc4 -> d_rkh
        cs = cs[:-2] if (dq_ and not q1c) else cs
        f8 = f8 or cs == "d_rkhf"
        cs = cs[:-1] if (f8 or nw_) else cs
        if cs in ("d_router", "d_rk", "d_rk0", "d_rkh"):  # fused router + tables (+ the EP decode kernel;
            #                                                 rk0: no items; rkh: 2 local experts hot -> 8 items)
            Tq = h_.shape[0]
            lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
            rmq = (torch.zeros if cs == "d_rk0" or (sp_rk and rank % 4) else torch.ones)(Tq, 1, device=dev) + zt
            tb = dict(zip(MK.TABLE_NAMES, MD._kern("router")[2](h_, L["gate_b"], bias_n[nhot] if nhot else
                                                                 bias_hot if cs == "d_rkh" else
                                                                 L["bias_r"], local_rep=lrep,
                                                                 RC=min(E_L, 8) * Tq, rmask=rmq)))
            if cs == "d_router":
                return x + zt * tb["row_w"].sum()
            xa = torch.cat([h_, h_.new_zeros(1, H)])
            kk = dict(allrows=True, scratch_out=MD.SCRATCH_OUT, dbg=dbg, wide_fin=not nw_, dq=dq_, dpf=dpf_,
                      ctile=ct_, ctc=cc_)
            if L.get("lr"):
                kk.update(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, **(dict(fp8_act=True) if f8 else {}))
            kk.update(XKW)
            o = MD.consume_scratch(MD._kern("ep_decode")[2](
                xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
                tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], **kk))
            return x + zt * o[0:1].float().sum()
        if case in ("d_rkhu", "d_rk0u"):  # router + tables + EP kernel fused in one NKI call (2 hot items / none)
            Tq = h_.shape[0]
            lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
            rmq = (torch.zeros if case == "d_rk0u" else torch.ones)(Tq, 1, device=dev) + zt
            res = MD._kern("ep_decode_fused")[2](h_.contiguous(), L["gate_b"], bias_hot if case == "d_rkhu" else
                                                 L["bias_r"], lrep, rmq, L["up"], L["up_s2t"], L["down"], L["ds"],
                                                 L["nw"], RC=min(E_L, 8) * Tq, up_run=8192, nr_up=4, dn_qb=True,
                                                 dn_run=8192, nr_dn=4)
            return x + zt * MD.consume_scratch(res)[0:1].float().sum()
        if case in ("d_cmpf", "d_cmpw", "d_cmpwz", "d_cmpwr", "d_cmpwk", "d_cmpu"):  # device check (cmpw: wide vs plain epilogue, bf16) of fp8_act: rel. difference to the bf16 kernel on 2 hot items (all rows)
            Tq = h_.shape[0]
            lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
            # cmpwz: no items on this rank (rmask 0); cmpwr: the random routing (most ranks 0-1 items); cmpwk: as
            # cmpwr with the wide planes kept as outputs (wide_keep, the j314 fix) - cmpw* without it, scratch_out=0
            rmq = (torch.zeros if case == "d_cmpwz" else torch.ones)(Tq, 1, device=dev) + zt
            tb = dict(zip(MK.TABLE_NAMES, MD._kern("router")[2](h_, L["gate_b"], L["bias_r"] if case in (
                "d_cmpwz", "d_cmpwr", "d_cmpwk") else bias_hot, local_rep=lrep,
                                                                 RC=min(E_L, 8) * Tq, rmask=rmq)))
            xa = torch.cat([h_, h_.new_zeros(1, H)])
            o = []
            for f_ in ((False, True) if case in ("d_cmpf", "d_cmpu") else ("plain", False)):
                sco = MD.SCRATCH_OUT if case in ("d_cmpf", "d_cmpw") else False
                o.append(MD.consume_scratch(MD._kern("ep_decode")[2](
                    xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
                    tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], allrows=True,
                    scratch_out=sco, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4,
                    wide_fin=f_ != "plain", wide_keep=case not in ("d_cmpwz", "d_cmpwr"),
                    **((dict(fp8_up=True, ctile=2) if case == "d_cmpu" else dict(fp8_act=True)) if f_ is True
                       else {}))).float())
            rel = (o[1] - o[0]).norm() / o[0].norm().clamp_min(1e-30)
            # every rank's rel. difference summed over the world (a NaN anywhere shows)
            return x * 0 + coll.ar(rel.reshape(1, 1).expand(1, 128).contiguous(), "world")[0, 0]
        if case == "d_shared":  # all T gathered rows, 128-column slice (dense_tp 64)
            sh = torch.relu((h_ @ sh_up_T.T).float()).square().to(torch.bfloat16) @ sh_down
            return x + zt * sh[0:1].float().sum()
        if case == "d_shared16":  # own row, 512-column slice, all-reduce over attn_tp
            sh = torch.relu((x.to(torch.bfloat16) @ sh_up16.T).float()).square().to(torch.bfloat16) @ sh_dn16
            return x + coll.ar(sh, "attn_tp").float() * zt
        if case in ("d_red2", "d_red2b", "d_red1b"):  # world reduction of [T, 2H] fp32 / bf16, [T, H] bf16
            hf = h_ if case != "d_red2" else h_.float()
            both = hf if case == "d_red1b" else torch.cat([hf, hf], dim=-1)
            return coll.red(both).float()[:, :H] * 0.5 + x * 0.5
        raise KeyError(case)

    def piece(x):
        if case.startswith("d_"):
            return d_piece(x)
        if case.startswith("q_"):
            return q_piece(x)
        if case == "p_route":
            x1, h_, w8, ids = NO.moe_pre_body(x, x, n, None, None, gd, rmask, kernel_router=False, top_k=8,
                                              scaling=2.828, gath=coll.gath)
            return x1 + zt * w8.sum()
        if case == "p_tables":
            t = M_.prefill_tables_dev(ids_f + (zt * x[0, 0]).to(torch.int32), w_f, None, None, None, L["local"], 0, 1,
                                      W_, 0)
            return x + zt * t["slot_w"].sum()
        h_ = coll.gath(x.to(torch.bfloat16))
        if case in ("p_kern", "p_kernb"):
            xa = torch.cat([h_, h_.new_zeros(1, H)])
            pl = MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tf["item_e"],
                                           tf["item_src"], tf["n_items"], dn_qb=bool(L.get("lr")),
                                           slot_w=tf["slot_w"], planes_bf16=case == "p_kernb")
            return x + zt * pl[0:1].float().sum()
        if case == "p_shared":
            sh = (torch.relu((h_ @ sh_up_T.T).float()).square().to(torch.bfloat16) @ sh_down).float()
            return x + zt * sh.sum()
        if case in ("p_red", "p_redb"):
            both = torch.cat([h_.float(), h_.float()], dim=-1)
            r = coll.red(both.to(torch.bfloat16)).float() if case == "p_redb" else coll.red(both)
            return r[:, :H] * 0.5 + x * 0.5
        raise KeyError(case)

    def layer(x):
        if case.startswith(("p_", "q_", "d_")):
            return piece(x)
        a = x
        if case == "dec_kl2":  # today's two gathers + fp32 reduction
            MK.DECODE_GATH1, MK.DECODE_RED_BF16 = False, False
        if case == "dec_klb":  # one gather + bf16 reduction
            MK.DECODE_GATH1, MK.DECODE_RED_BF16 = True, True
        if case == "dec_klbg":  # + the shared expert over the group's attn_tp ranks (own rows, 512 columns)
            MK.DECODE_GATH1, MK.DECODE_RED_BF16 = True, True
            return MK.moe_decode_kl_body(x, a, n, gd, rmask, L, sh_up16, sh_dn16, gath=coll.gath, red=coll.red,
                                         ar=coll.ar, **kw)
        if etp:
            if case.endswith("c2"):
                MK.DECODE_CTILE = 2
            return MEt.moe_etp_decode_body(x, a, n, rmask, Le, sh_up_T, sh_down, gath=coll.gath, red=coll.red,
                                           tp_ar=lambda t: coll.ar(t, "moe_tp"), moe_tp=lay.moe_tp)
        if case in ("dec_klc", "dec_klc2", "dec_klcc2"):  # TensorE column tiling in the EP kernel (4 / 2 quadrants)
            MK.DECODE_CTILE = 2 if case.endswith("2") else 4
            MK.DECODE_CTC = case == "dec_klcc2"
        if case == "dec_klu":  # router + EP kernel fused
            MK.DECODE_FUSED_EP = 1
        if case == "dec_klu2":  # + per-program tables, x^T reuse (ERGO_MOE_FUSED_EP=2)
            MK.DECODE_FUSED_EP = 2
        if case == "dec_klk":  # scratch keep-alive by a runtime zero (ERGO_MOE_KEEPALIVE=rt)
            MD.KEEPALIVE = "rt"
        if case == "dec_klfu":  # E4M3 x on the up projection only
            MK.DECODE_FP8_UP = True
        if case == "dec_klf":  # E4M3 activations in the EP decode kernel
            MK.DECODE_FP8_ACT = True
        if case in ("dec_kl1p", "dec_kl1pb"):  # one EP kernel pass per 128 gathered rows (multi-tile epilogue;
            MD.DECODE_1PASS = True                # ERGO_MOE_DECODE_1PASS); b: + bf16 [routed | shared] reduction
            MK.DECODE_RED_BF16 = case == "dec_kl1pb"
        if case in ("dec_kl", "dec_kl2", "dec_klb", "dec_klf", "dec_klu", "dec_klc", "dec_klc2", "dec_klcc2",
                    "dec_klfu", "dec_kl1p", "dec_kl1pb", "dec_klu2", "dec_klk"):
            return MK.moe_decode_kl_body(x, a, n, gd, rmask, L, sh_up_T, sh_down, gath=coll.gath, red=coll.red, **kw)
        if case in ("dec_torch", "pre_torch"):
            return MK.ffn_moe_kl_body(x, a, n, gd, L, sh_up_T, sh_down, e0, rmask, eps=1e-12, gath=coll.gath,
                                      red=coll.red, **kw)
        T = lay.attn_dp * R
        if case in ("c_pre_new_old", "c_pre_new_old_f"):
            # device equality: the nki2 layer with the new defaults (own-row router + split gather + no plane
            # zeroing) vs the old path (router on the gathered rows, packed nothing, zeroed planes), same inputs
            W, _ = MK.prefill_capacity_static(T, E_L, WORLD, 1)
            b_ = case == "c_pre_new_old"  # bf16 planes + reduction (the profiles); _f: fp32
            outs = []
            for lr_, sg_, nz_ in ((0, 0, 0), (1, 1, 1)):
                MK.PREFILL_LOCAL_ROUTER, MK.PREFILL_SPLIT_GATHER, MK.PREFILL_NOZERO = bool(lr_), bool(sg_), bool(nz_)
                outs.append(MK.moe_prefill_dense_body(x, a, n, gd, rmask, L, sh_up_T, sh_down, W=W, gath=coll.gath,
                                                      red=coll.red, red_bf16=b_, planes_bf16=b_, ar=coll.ar, **kw))
            d = (outs[1].float() - outs[0].float()).abs()
            ne = (outs[1].float() != outs[0].float()).float().sum()
            st = torch.stack([d.max(), ne, outs[0].float().abs().max()]).reshape(1, 3)
            st = coll.ar(st.expand(1, 3).contiguous(), "world")  # summed over ranks: any difference shows
            return x * 0 + st[0:1, 0:1]  # sum over ranks of the max |new - old| (0: bitwise equal everywhere)
        if case in ("c_fuse", "c_keep"):  # device equality: the decode MoE layer with ERGO_MOE_FUSED_EP=2 (c_fuse) /
            #  ERGO_MOE_KEEPALIVE=rt (c_keep) vs the default, same inputs, one region: [relative difference, max
            #  |difference|] summed over ranks
            outs = []
            for v_ in (0, 1):
                if case == "c_fuse":
                    MK.DECODE_FUSED_EP = 2 * v_
                else:
                    MD.KEEPALIVE = "rt" if v_ else "bits"
                outs.append(MK.moe_decode_kl_body(x, a, n, gd, rmask, L, sh_up_T, sh_down, gath=coll.gath,
                                                  red=coll.red, **kw).float())
            d_ = outs[1] - outs[0]
            st = torch.cat([(d_ ** 2).sum().reshape(1, 1), (outs[0] ** 2).sum().reshape(1, 1),
                            d_.abs().max().reshape(1, 1)], 1)
            st = coll.ar(torch.nn.functional.pad(st, (0, 125)).contiguous(), "world")[0:1, 0:3]
            rel = torch.cat([torch.sqrt(st[:, 0:1] / st[:, 1:2].clamp_min(1e-30)), st[:, 2:3]], 1)
            return x * 0 + torch.nn.functional.pad(rel, (0, x.shape[1] - 2, 0, x.shape[0] - 1))
        if case in ("c_lone", "c_lonr", "c_lonb"):
            # C32 fr regression shape (engine2 j444: the MoE output wrong at a 30-row lone-group prefill tail, R 64):
            # group 0 holds 30 real rows, groups 1-3 none (c_lonb: every row real, the control); padding rows zero
            # (c_lone) or random (c_lonr). Same inputs through: nki2 as on main before baeeb45 (det tables via the
            # slot_first branch, W + 2), nki2 as restored (j383-era), the NKI decode MoE (chunked), the torch MoE on
            # the kernel copy (fef49da up scales). Returns sqrt(sum |v - torch|^2 / sum |torch|^2) over the real rows
            # of all ranks for [main nki2 (case+main only), j383 nki2 (without +main), decode MoE].
            gq = lay.attn_coords(rank)[0]
            rml = torch.zeros(R, 1, device=dev) + zt
            if case == "c_lonb":
                rml = rml + 1.0
            elif gq == 0:
                rml = rml + (torch.arange(R, device=dev).view(R, 1) < 30).float()
            xl = x * rml if case == "c_lone" else x
            W0, _ = MK.prefill_capacity_static(T, E_L, WORLD, 1)
            kp = dict(gath=coll.gath, red=coll.red, red_bf16=True, planes_bf16=True, ar=coll.ar, **kw)
            # (main's det branch: the tables called with nozero=True, see the setup below; slot_first unused)
            o_main = MK.moe_prefill_dense_body(xl, xl, n, gd, rml, L, sh_up_T, sh_down, W=W0 + 2, **kp).float() \
                if LONE_MAIN else torch.zeros_like(x)
            o_383 = MK.moe_prefill_dense_body(xl, xl, n, gd, rml, L, sh_up_T, sh_down, W=W0, **kp).float() \
                if not LONE_MAIN else torch.zeros_like(x)
            o_dec = MK.moe_decode_kl_body(xl, xl, n, gd, rml, L, sh_up_T, sh_down, gath=coll.gath, red=coll.red,
                                          **kw).float() if R <= 64 else torch.zeros_like(x)  # (R > 64: not run)
            o_t = MK.ffn_moe_kl_body(xl, xl, n, gd, L, sh_up_T, sh_down, e0, rml, eps=1e-12, gath=coll.gath,
                                     red=coll.red, **kw).float()
            den = ((o_t * rml) ** 2).sum().reshape(1, 1)
            nums = [(((o_ - o_t) * rml) ** 2).sum().reshape(1, 1) for o_ in (o_main, o_383, o_dec)]
            st = torch.nn.functional.pad(torch.cat(nums + [den], 1), (0, 124))
            st = coll.ar(st.contiguous(), "world")[0:1, 0:4]
            rel = torch.sqrt(st[:, 0:3] / st[:, 3:4].clamp_min(1e-30))
            return x * 0 + torch.nn.functional.pad(rel, (0, x.shape[1] - 3, 0, x.shape[0] - 1))
        if case == "c_pre_fp8x":  # device accuracy: nki2 layer with E4M3 rows (FP8_X) vs bf16, same inputs, one region
            W, _ = MK.prefill_capacity_static(T, E_L, WORLD, 1)
            outs = []
            for f_ in (False, True):
                MK.PREFILL_FP8_X = f_
                outs.append(MK.moe_prefill_dense_body(x, a, n, gd, rmask, L, sh_up_T, sh_down, W=W, gath=coll.gath,
                                                      red=coll.red, red_bf16=True, planes_bf16=True, ar=coll.ar,
                                                      **kw).float())
            rel = ((outs[1] - outs[0]).norm() / outs[0].norm().clamp_min(1e-30)).reshape(1, 1)
            rel = coll.ar(rel.expand(1, 128).contiguous(), "world")[0:1, 0:1] / WORLD  # mean over ranks
            return x * 0 + rel
        if case == "c_dec1p":  # device accuracy: one-pass (multi-tile epilogue) vs chunked EP decode, same inputs, one
            # region; [0]: the bench's routing, [1]: every token routed to experts 0-7 (router bias: ranks 0-1 hold
            # 4 routes per token = 4 full epilogue tiles at T 128, every other rank none)
            rels = []
            for heavy in (False, True):
                n_ = dict(n)
                if heavy:
                    rb_ = n["router_bias"]
                    n_["router_bias"] = rb_ + 100.0 * (torch.arange(rb_.shape[-1], device=rb_.device) < 8).to(rb_.dtype)
                outs = []
                for op_ in (False, True):
                    MD.DECODE_1PASS = op_
                    outs.append(MK.moe_decode_kl_body(x, a, n_, gd, rmask, L, sh_up_T, sh_down, gath=coll.gath,
                                                      red=coll.red, **kw).float())
                rels.append(((outs[1] - outs[0]).norm() / outs[0].norm().clamp_min(1e-30)).reshape(1, 1))
            rel = torch.nn.functional.pad(torch.cat(rels, 1), (0, 126))
            rel = coll.ar(rel.contiguous(), "world")[0:1, 0:2] / WORLD  # mean over ranks
            return x * 0 + torch.nn.functional.pad(rel, (0, x.shape[1] - 2, 0, x.shape[0] - 1))
        if case in ("pre_nki2", "pre_nki2b", "pre_nki2bg"):
            W, _ = MK.prefill_capacity_static(T, E_L, WORLD, 1)
            b = case != "pre_nki2"
            g_ = case == "pre_nki2bg"  # + shared expert over the group's attn_tp ranks (ERGO_SHARED_GROUP)
            return MK.moe_prefill_dense_body(x, a, n, gd, rmask, L, sh_up16 if g_ else sh_up_T,
                                             sh_dn16 if g_ else sh_down, W=W, gath=coll.gath, red=coll.red,
                                             red_bf16=b, planes_bf16=b, ar=coll.ar, **kw)
        if case == "pre_nki1":
            k = MK.prefill_consts(ops, R)
            return MK.moe_prefill_region_body(x, a, n, gd, rmask, L, k["own"], k["own_valid"], k["owner"], k["perm"],
                                              k["rank_t"], sh_up_T, sh_down, world=WORLD, W=k["W"], C=k["C"],
                                              gath=coll.gath, a2a=coll.a2a, ag=coll.ag, red=coll.red,
                                              own_group=k["grp"], **kw)
        raise KeyError(case)

    def chain(x):
        for _ in range(N):
            x = layer(x)
        return x

    rec = dict(case=case_full, R=R, N=N)
    if case.startswith("q_kern"):
        rec["n_items_rank0"] = int(tf["n_items"].reshape(-1)[0].cpu())
    try:
        f = comp(chain)
        x0 = (torch.randn(R, H, generator=g) * 0.1).to(dev)
        sync()
        t0 = time.time()
        if rank == 0:
            with native_precompile():
                f(x0)
        sync()
        o = f(x0)
        o.reshape(-1)[:1].cpu()
        rec["compile_first_s"] = round(time.time() - t0, 1)
        ts = []
        for _ in range(3):
            sync()
            t1 = time.perf_counter()
            for _ in range(args.iters):
                o = f(x0)
            o.reshape(-1)[:1].cpu()
            ts.append((time.perf_counter() - t1) * 1e3 / args.iters)
        rec["ms"] = round(statistics.median(ts), 3)
        if rank == 0:  # HBM categories of rank 0's device (dma_rings: the region's DMA descriptor rings)
            try:
                from merlin.serving.ergo.neuron.bench.bench_load import hbm_snapshot
                snap = hbm_snapshot()
                dv = sorted(snap)[0] if snap else None
                d0 = snap.get(dv, {}) if dv is not None else {}
                rec["hbm_gib"] = {k: round(v / 2 ** 30, 3) for k, v in d0.items()
                                  if k.split(".")[0] in ("dma_rings", "model_shared_scratchpad", "tensors")
                                  or k in ("present", "peak")}
            except Exception as e:  # noqa: BLE001
                rec["hbm_err"] = repr(e)[-120:]
        rec["finite"] = bool(torch.isfinite(o.float()).all().cpu())
        if case.startswith("c_pre_new_old"):
            rec["maxabs_diff_summed_over_ranks"] = float(o.reshape(-1)[0].cpu())
        if case == "c_pre_fp8x":
            rec["relerr_fp8x_vs_bf16_mean_over_ranks"] = float(o.reshape(-1)[0].cpu())
        if case in ("d_keepw", "d_keepwh"):  # [bits - plain, rt - plain, bits - rt] relative, summed over ranks
            rec["keep_wide_vs_plain_bits_rt_bitsrt"] = [float(v) for v in o.reshape(-1)[:3].float().cpu()]
        if case in ("c_fuse", "c_keep"):  # [relative difference, max |difference| summed over ranks] vs default
            rec["variant_vs_default_rel_maxabs"] = [float(v) for v in o.reshape(-1)[:2].float().cpu()]
        if case in ("c_lone", "c_lonr", "c_lonb"):  # rel. to the torch MoE: [main nki2, j383 nki2, decode MoE]
            rec["relerr_vs_torch_main_383_dec"] = [float(v) for v in o.reshape(-1)[:3].float().cpu()]
        if case == "c_dec1p":  # [bench routing, all tokens on experts 0-7]
            rec["relerr_1pass_vs_chunked_mean_over_ranks"] = [float(v) for v in o.reshape(-1)[:2].float().cpu()]
        if case in ("d_cmpf", "d_cmpw", "d_cmpwz", "d_cmpwr", "d_cmpwk", "d_cmpu"):
            rec["relerr_vs_ref"] = round(float(o.reshape(-1)[0].cpu()), 5)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-300:]
    if rank == 0:
        print("ROW " + json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "rows.jsonl"), "a") as fo:
            fo.write(json.dumps(rec) + "\n")
    sync()


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="dec_kl:1:1,4,16")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--budget", type=float, default=600)
    ap.add_argument("--real1", type=int, default=1, help="decode: 1 real row per group (C1), padding elsewhere")
    ap.add_argument("--c1", type=int, default=0, help="decode: ONE real row in the step (DP group 0), as at C1")
    ap.add_argument("--c1rows", type=int, default=0, help="decode: this many real rows, all in DP group 0 (verify)")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_layers"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    cores = sorted(int(c) for c in vis.split(",") if c.strip())[:WORLD]
    assert len(cores) == WORLD, vis
    ctx = mp.get_context("spawn")
    for spec in args.cases.split():
        case, R, Ns = spec.split(":")
        for N in [int(v) for v in Ns.split(",")]:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            ps = [ctx.Process(target=_rank, args=(r, port, case, int(R), N, args, cores)) for r in range(WORLD)]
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
            r = dict(case=case, R=int(R), N=N, status=st, wall_s=round(time.time() - t0, 1))
            print("ROW " + json.dumps(r), flush=True)
            with open(os.path.join(args.out, "rows.jsonl"), "a") as fo:
                fo.write(json.dumps(r) + "\n")
            time.sleep(8)


if __name__ == "__main__":
    main()
