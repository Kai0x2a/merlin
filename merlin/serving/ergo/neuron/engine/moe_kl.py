"""One expert copy for the EP engine paths (moe_tp 1; owner: moe agent): the experts live ONLY in the NKI kernel
layout (`moe_device.ep_layer_weights`), and the torch MoE body reads them back through `moe_layout`'s inverse views
(bit-exact canonical arrays, materialised per call the same way the torch body already dequantises them). So the
NKI option-A prefill MoE and the torch decode MoE (per-layer or inside block regions) share one HBM copy.

Engine option `moe_prefill=nki` (with `moe_impl=torch`): prefill rows (R > 16) take the NKI option-A path
(`NeuronOps._moe_nki`), decode rows the torch body below; block regions for decode-only steps keep working
(`block_body(moe_fn=block_moe_kl)`).
"""
from __future__ import annotations

import torch


TABLE_NAMES = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")


def _no():
    from . import neuron_ops as NO
    return NO


def kl_experts(Lk, H: int):
    """Kernel-layout layer weights -> canonical (ups [E_L, H, I] fp8, ups_s [E_L, I], downs [E_L, I, H] fp8,
    downs_s [E_L, H], enorm [E_L, H]) views."""
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    ups = ML.up_canonical(Lk["up"], H)
    I = ups.shape[2]
    # up scales: the load-time canonical copy (up_sc) - no in-region sqrt / int32 bit ops (device: wrong scales)
    us = Lk["up_sc"] if "up_sc" in Lk else ML.up_scale_canonical(Lk["up_s2t"], I)
    return (ups, us, ML.down_canonical(Lk["down"], H, bool(Lk.get("lr"))), Lk["ds"], Lk["nw"])


def shared_group() -> bool:
    """ERGO_SHARED_GROUP=1 (with ERGO_MOE_ONE_COPY=1): the shared expert is sliced over the DP group's attn_tp ranks
    (I_shared / attn_tp columns each) instead of the whole world: each rank runs it on its group's own rows only and
    the partial is all-reduced over attn_tp, so the world reduction carries the routed partial alone ([T, H] instead
    of [T, 2H]). The weights follow (NeuronOps / ShardWeights read the attn_tp slice)."""
    import os
    return os.environ.get("ERGO_SHARED_GROUP", "0") == "1"


def _combine(routed, x1, h, n, sh_up_T, sh_down, *, red, ar, eps, bf16: bool = False):
    """[routed partial of the T gathered rows | shared expert] -> the group's FFN output rows f (before post norm)."""
    NO = _no()
    MM = NO.MM
    Hd = routed.shape[1]
    if shared_group():
        hl = NO._rms(x1, n["ffn_norm"], eps).to(MM)                       # the group's own rows
        sh = torch.relu((hl @ sh_up_T.T).float()).square().to(MM) @ sh_down
        r = red(routed.to(torch.bfloat16) if bf16 else routed.float()).float()
        s_ = ar(sh if bf16 else sh.float(), "attn_tp").float()
        return r + NO._rms(s_, n["shared_norm"], eps)
    sh = torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down            # bf16 (fp32 accumulation)
    if bf16:
        both = red(torch.cat([routed.to(torch.bfloat16), sh], dim=-1)).float()
    else:
        both = red(torch.cat([routed.float(), sh.float()], dim=-1))
    return both[:, :Hd] + NO._rms(both[:, Hd:], n["shared_norm"], eps)


def ffn_moe_kl_body(x, a, n, gate, Lk, sh_up_T, sh_down, e0, rmask, *, eps, top_k, scaling, gath, red, ar=None):
    """`neuron_ops.ffn_moe_body` (same math) with the experts read from the kernel layout."""
    NO = _no()
    ups, ups_s, downs, downs_s, enorm = kl_experts(Lk, x.shape[1])
    if not shared_group():
        return NO.ffn_moe_body(x, a, n, gate, ups, ups_s, downs, downs_s, enorm, sh_up_T, sh_down, e0, rmask,
                               eps=eps, top_k=top_k, scaling=scaling, gath=gath, red=red)
    MM = NO.MM
    x1 = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    hf = gath(NO._rms(x1, n["ffn_norm"], eps))
    rm = gath(rmask)
    h = hf.to(MM)
    sc = torch.sigmoid(h.float() @ gate.float())
    ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices
    w = sc.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float() * rm
    routed = torch.zeros_like(hf)
    for j in range(ups.shape[0]):
        wj = (w * (ids == e0 + j).float()).sum(-1, keepdim=True)
        up = ups[j].to(MM) * ups_s[j].to(MM)
        down = downs[j].to(MM) * downs_s[j].to(MM)
        y = (torch.relu((h @ up).float()).square().to(MM) @ down).float()
        routed = routed + NO._rms(y, enorm[j], eps) * wj
    f = _combine(routed, x1, h, n, sh_up_T, sh_down, red=red, ar=ar, eps=eps)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x1, n["post_ffn_residual"])


def moe_decode_kl_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k: int, scaling: float, gath, red,
                       ar=None, rm_all=None, ax_all=None, own=None):
    """NKI EP decode MoE layer (moe_decode=nki) on the kernel-layout copy, in ONE region (also inside decode blocks):
    residual + ffn_norm + torch router on the gathered rows; padding rows route NOWHERE (ids -1: no work items, unlike
    `_spread_pads`); device tables + `moe_ep_decode` (only the routed experts' FP8 weights are read, in-kernel), the
    shared expert, one reduction of [routed | shared]. Rank-uniform shapes and kernel (no data-dependent picks); the
    decode kernel runs every item on both LNC programs (equal trip counts).
    ax_all (the decode collective restructure, INTERFACES "Decode MoE input: one world all-reduce"): [dp * R, 2H] =
    [attention output (reduced over attn_tp) | residual x] of EVERY DP group's rows (group-major), from ONE world
    all-reduce on the attention side; then `x` / `a` are unused, the residual + ffn_norm run on all rows (no
    all-gather), `own` (Coll.own) picks this group's rows of the new residual, and rm_all is required."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    NO = _no()
    MM, eps = NO.MM, NO.eps_g()
    import math
    if ax_all is not None:
        assert rm_all is not None and own is not None
        Hd = ax_all.shape[1] // 2
        x1a = NO._gate(NO._rms(ax_all[:, :Hd], n["post_attention_norm"], eps), ax_all[:, Hd:],
                       n["post_attention_residual"])
        h, rm = NO._rms(x1a, n["ffn_norm"], eps).to(MM), rm_all
        x = own(x1a)
    else:
        x = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
        hl = NO._rms(x, n["ffn_norm"], eps).to(MM)
        if rm_all is not None:  # the step's gathered row mask, host-built (ops.rmask_all / block_body rmask_all)
            h, rm = gath(hl), rm_all
        elif DECODE_GATH1:  # one all-gather of [rows | mask]
            Hd = hl.shape[1]
            hr = gath(torch.cat([hl, rmask.to(MM).reshape(-1, 1).expand(-1, 32)], dim=1))
            h, rm = hr[:, :Hd].contiguous(), hr[:, Hd:Hd + 1].float()
        else:
            h = gath(hl)
            rm = gath(rmask)
    T, Hd = h.shape
    E_L = L["local"].shape[0]
    RC = min(E_L, 8) * T
    if (DECODE_FUSED_ROUTER and "gate_b" in L and top_k == 8 and abs(scaling - math.sqrt(8.0)) < 1e-6
            and RC <= 128):
        # router kernel + work tables in ONE call (ergo_router(local_rep=, RC=, rmask=); j149: ~25 us less than
        # torch router + tables per layer), then the EP decode kernel
        lrep = L["local_rep"] if "local_rep" in L else \
            L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
        lkw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
        if DECODE_FP8_ACT and L.get("lr"):
            lkw["fp8_act"] = True
        elif DECODE_FP8_UP and L.get("lr"):
            lkw["fp8_up"] = True
        if DECODE_CTILE > 1 and L.get("lr") and T <= 128 // DECODE_CTILE:
            lkw["ctile"] = DECODE_CTILE
            if DECODE_CTC:
                lkw["ctc"] = True
        rmf = rm.float().reshape(T, 1).contiguous()
        if DECODE_FUSED_EP and "dump" not in L:  # router + tables + EP decode: one NKI call
            res = MD._kern("ep_decode_fused")[2](h.contiguous(), L["gate_b"], L["bias_r"], lrep, rmf, L["up"],
                                                 L["up_s2t"], L["down"], L["ds"], L["nw"], RC=RC,
                                                 priv=DECODE_FUSED_EP >= 2, **lkw)
            routed = MD.consume_scratch(res)[:T].float()
            f = _combine(routed, x, h, n, sh_up_T, sh_down, red=red, ar=ar, eps=eps, bf16=DECODE_RED_BF16)
            return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])
        tb = dict(zip(TABLE_NAMES, MD._kern("router")[2](h, L["gate_b"], L["bias_r"], local_rep=lrep, RC=RC,
                                                           rmask=rmf)))
        if "dump" in L:  # ERGO_MOE_DUMP_IDS: this rank's [n_items, item slots] into the layer's ring
            ne = min(7, tb["item_e"].numel())
            row = torch.cat([tb["n_iter"].reshape(-1)[:1].to(torch.int32).view(1, 1),
                             tb["item_e"].reshape(1, -1)[:, :ne].to(torch.int32),
                             torch.full((1, 7 - ne), -1, dtype=torch.int32, device=h.device)], dim=1)
            L["dump"].index_copy_(0, L["dump_i"] % DUMP_RING, row)
            L["dump_i"].add_(1)
        routed = MD.consume_scratch(MD._kern("ep_decode")[2](  # (allrows: no zero pad row needed, x_pad=False)
            h.contiguous(), L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
            tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], allrows=True,
            scratch_out=MD.SCRATCH_OUT, x_pad=False, **lkw))[:T].float()
    else:
        sc = torch.sigmoid(h.float() @ gate.float())
        ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices.to(torch.int32)
        w8 = sc.gather(1, ids.long())
        w8 = (w8 / (w8.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float()
        ids = torch.where(rm.view(-1, 1) > 0, ids, torch.full_like(ids, -1))
        w8 = w8 * rm.view(-1, 1)
        routed = MD.moe_decode_ep(h, w8, ids, L, tables="torch", fp8_act=DECODE_FP8_ACT,  # (ctile: one-pass only,
                                  ctile=DECODE_CTILE if MD.DECODE_1PASS else 1)[:T].float()  # the chunks as gated)
    f = _combine(routed, x, h, n, sh_up_T, sh_down, red=red, ar=ar, eps=eps, bf16=DECODE_RED_BF16)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def block_moe_kl(x, a, Ld, rmask, e0, *, eps, top_k, scaling, ar, gath, red, pre1=None, a2a=None, ag=None,
                 pre2=None, dec=False, rm_all=None, ax_all=None, own=None):
    """block_body's MoE layer when the experts are kernel-layout only (`Ld["kl"]`); prefill rows under
    moe_prefill=nki1 take the one-region NKI option-A body (pre1 = (world, W, C, own_group), `Ld["pre1"]` tensors)."""
    if dec and x.shape[0] <= DECODE_MAX_ROWS:  # NKI decode MoE (moe_decode=nki)
        return moe_decode_kl_body(x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], Ld["sh_up_T"], Ld["sh_down"],
                                  top_k=top_k, scaling=scaling, gath=gath, red=red, ar=ar, rm_all=rm_all,
                                  ax_all=ax_all, own=own)
    if pre2 is not None and x.shape[0] > 16:  # dense combine (W static)
        return moe_prefill_dense_body(x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], Ld["sh_up_T"], Ld["sh_down"],
                                      top_k=top_k, scaling=scaling, W=pre2, gath=gath, red=red,
                                      red_bf16=DENSE_RED_BF16, planes_bf16=DENSE_PLANES_BF16, ar=ar, rm_all=rm_all)
    if pre1 is not None and x.shape[0] > 16:
        world, W, C, grp = pre1
        k = Ld["pre1"]
        return moe_prefill_region_body(x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], k["own"], k["own_valid"],
                                       k["owner"], k["perm"], k["rank_t"], Ld["sh_up_T"], Ld["sh_down"], top_k=top_k,
                                       scaling=scaling, world=world, W=W, C=C, gath=gath, a2a=a2a, ag=ag, red=red,
                                       own_group=grp)
    return ffn_moe_kl_body(x, a, Ld["n"], Ld["gate"], Ld["kl"], Ld["sh_up_T"], Ld["sh_down"], e0, rmask, eps=eps,
                           top_k=top_k, scaling=scaling, gath=gath, red=red, ar=ar)


def kl_active(ops) -> bool:
    """True once the torch expert copies were dropped (only the kernel layout is left)."""
    return getattr(ops, "_nki_L", None) is not None and any("ups" not in ops.L[i] for i in ops._nki_L)


def kl_layer(ops, i: int, x, a):
    """NeuronOps layer dispatch for an MoE layer once the experts are kernel-layout only."""
    c, Ld = ops.cfg, ops.L[i]
    impl, pre = ops.options.get("moe_impl"), ops.options.get("moe_prefill", "torch")
    R = x.shape[0]
    if R <= DECODE_MAX_ROWS and ops.options.get("moe_decode") == "nki" and impl == "torch":  # NKI decode, one copy
        dump_init(ops)
        _dump_tick(ops)
        return ops._timed("moe_dec_kl", ops.r_moe_dec_kl, x, a, Ld["n"], Ld["gate"], ops.rmask, ops._nki_L[i],
                          Ld["sh_up_T"], Ld["sh_down"], top_k=c.num_experts_per_tok,
                          scaling=c.moe_routed_scaling_factor, gath=ops.coll.gath, red=ops.coll.red, ar=ops.coll.ar,
                          rm_all=ops.rmask_all)
    if R > 16 and pre == "nki1":  # one region, device tables
        return kl_prefill_one_region(ops, i, x, a)
    if R > 16 and pre == "nki2":  # one region, device tables, dense combine
        return kl_prefill_dense(ops, i, x, a)
    if (R > 16 and (impl == "nki" or pre == "nki")) or (R <= 16 and impl in ("nki", "nki_decode")):
        return ops._moe_nki(i, x, a)
    return ops._timed("ffn_moe_kl", ops.r_moe_kl, x, a, Ld["n"], Ld["gate"], ops._nki_L[i], Ld["sh_up_T"],
                      Ld["sh_down"], ops.e0_t, ops.rmask, eps=c.rms_norm_eps, top_k=c.num_experts_per_tok,
                      scaling=c.moe_routed_scaling_factor, gath=ops.coll.gath, red=ops.coll.red, ar=ops.coll.ar)


def dump_init(ops):
    """ERGO_MOE_DUMP_IDS: a [DUMP_RING, 8] int32 ring + an int64 counter per MoE layer's kernel dict (device)."""
    if not DUMP_DIR or getattr(ops, "_dump_on", False):
        return
    import atexit
    for i, Lk in ops._nki_L.items():
        Lk["dump"] = torch.full((DUMP_RING, 8), -1, dtype=torch.int32).to(ops.dev)
        Lk["dump_i"] = torch.zeros(1, dtype=torch.int64).to(ops.dev)
    ops._dump_on, ops._dump_calls = True, 0
    atexit.register(dump_flush, ops)


def dump_flush(ops):
    """Rank file <dir>/rank<r>.pt = {"rank", "e_per", layer: (ring [DUMP_RING, 8] int32, count)}: ring row
    (count - k) % DUMP_RING is the k-th latest call; columns [n_items, item local slots (-1 pad)]; global expert =
    e0 + slot (EP whole experts)."""
    try:
        _os.makedirs(DUMP_DIR, exist_ok=True)
        d = {"rank": ops.rank, "e_per": ops.e_per, "e0": int(ops.e0)}
        for i, Lk in ops._nki_L.items():
            if "dump" in Lk:
                d[i] = (Lk["dump"].cpu(), int(Lk["dump_i"].cpu()))
        torch.save(d, _os.path.join(DUMP_DIR, f"rank{ops.rank:02d}.pt"))
    except Exception as e:  # noqa: BLE001 (diagnostics never break serving)
        print(f"moe dump_flush: {e!r}", flush=True)


def _dump_tick(ops):
    if getattr(ops, "_dump_on", False):
        ops._dump_calls += 1
        if ops._dump_calls % DUMP_FLUSH == 0:
            dump_flush(ops)


def kl_block_args(ops, layers, ws) -> dict:
    """NeuronOps.block kwargs when the experts are kernel-layout only. The NKI prefill MoE needs host tables between
    its router and its kernels, so prefill rows never run inside a block region under moe_prefill=nki."""
    dump_init(ops)
    _dump_tick(ops)
    pre = ops.options.get("moe_prefill")
    prefill = any(ln["Tq"] > 1 for ln in getattr(ops, "launches", ()))
    if pre == "nki" and prefill:
        raise ValueError("moe_prefill=nki: prefill steps run per-layer regions (host tables); nki1 can block")
    kw = ()
    R = ops.a_out.shape[0] - 1
    if ops.options.get("moe_decode") == "nki" and not prefill and R <= DECODE_MAX_ROWS:
        kw = (("dec", True),)
    use1 = pre == "nki1" and prefill and R > 16
    if pre == "nki2" and prefill and R > 16:
        W, _ = prefill_capacity_static(ops.dp * R, ops.e_per, ops.layout.moe_ep, 1)
        kw = (("pre2", W),)
    if use1:
        k = prefill_consts(ops, R)
        kw = (("pre1", (ops.layout.moe_ep, k["W"], k["C"], k["grp"])), ("a2a", ops.coll.a2a), ("ag", ops.coll.ag))
    for i, w in zip(layers, ws):
        if i in ops._nki_L:
            w["kl"] = ops._nki_L[i]
            if use1:
                w["pre1"] = {n_: k[n_] for n_ in ("own", "own_valid", "owner", "perm", "rank_t")}
    return dict(moe_fn=block_moe_kl, moe_kw=kw)


# ------------------------------------------------------------------------- one-region NKI prefill MoE (device tables)
def prefill_capacity_static(T: int, E_L: int, world: int, n_own: int, K: int = 8) -> tuple[int, int]:
    """(W, C) that hold ANY routing of T rows (no data dependence: one compiled shape per chunk size): W = E_L +
    ceil(T * min(K, E_L) / 128) work items, C = n_own * min(K, E_L) routes per (src, dst) rank pair (rounded to 8)."""
    from merlin.serving.ergo.neuron.ops import moe
    kl = min(K, E_L)
    U = moe.PREFILL_ITEM_ROWS
    W = E_L + -(-T * kl // U) + 1  # +1: equal trip counts
    W_det = E_L + -(-2 * min(T * (E_L - E_L // 2), T * kl) // U) + 1  # det tables: 2 x the larger program's items
    # +2 with the x-row prefetch (ERGO_MOE_PREFILL_XPF: it reads one row past each program); otherwise the j383 W
    return max(W, W_det) + (2 if PREFILL_XPF else 0), -(-n_own * kl // 8) * 8


def moe_prefill_region_body(x, a, n, gate, rmask, L, own, own_valid, owner, perm, rank_t, sh_up_T, sh_down, *,
                            top_k: int, scaling: float, world: int, W: int, C: int, gath, a2a, ag, red,
                            own_group: str):
    """The whole NKI option-A prefill MoE layer in ONE region: residual + ffn_norm + torch router, the work / combine
    tables on device (`moe.prefill_tables_dev`), prefill kernel -> all-to-all -> owner sum -> all-gather -> shared
    expert -> norms. No host round trip, so it can also sit in multi-layer prefill regions."""
    from merlin.serving.ergo.neuron.ops import moe
    NO = _no()
    x1, h, w8, ids = NO.moe_pre_body(x, a, n, None, None, gate, rmask, kernel_router=False, top_k=top_k,
                                     scaling=scaling, gath=gath)
    t = moe.prefill_tables_dev(ids, w8, owner, own, own_valid, L["local"], rank_t, world, W, C)
    tb = dict(item_e=t["item_e"], item_src=t["item_src"], n_items=t["n_items"])
    a2 = dict(slot_dst=t["slot_dst"], gidx=t["gidx"], w_own=t["w_own"])
    return NO.moe_post_prefill_body(x1, h, L, tb, a2, perm, sh_up_T, sh_down, n, world=world, C=C, a2a=a2a, ag=ag,
                                    red=red, own_group=own_group)


import os as _os

# nki2: reduce [routed | shared] in bf16 (half the world reduce-scatter bytes at SP); env ERGO_MOE_RED_BF16=1
DENSE_RED_BF16 = _os.environ.get("ERGO_MOE_RED_BF16", "0") == "1"
# nki2: route the prefill rows with the NKI router kernel (`ergo_router_rows`; env ERGO_MOE_NKI_ROUTER=0 -> torch)
PREFILL_NKI_ROUTER = _os.environ.get("ERGO_MOE_NKI_ROUTER", "1") == "1"
# moe_decode=nki: router + work tables as one NKI call (Ergo's top-8 only; env ERGO_MOE_DECODE_FUSED=0 -> torch)
DECODE_FUSED_ROUTER = (_os.environ.get("ERGO_MOE_DECODE_FUSED", "1") == "1"
                       and _os.environ.get("ERGO_MOE_FUSED_ROUTER", "1") == "1")  # either env "0" turns it off
# nki2: the kernel's per-token planes in bf16 (half their HBM: 128 instead of 256 MiB per MoE layer at SP T 4096)
DENSE_PLANES_BF16 = _os.environ.get("ERGO_MOE_PLANES_BF16", "0") == "1"
# nki2: route each group's own rows before the DP gather and gather the routing with the rows (same routing, 1/dp of
# the router work; env ERGO_MOE_PREFILL_LOCAL_ROUTER=0 -> route the gathered rows)
PREFILL_LOCAL_ROUTER = _os.environ.get("ERGO_MOE_PREFILL_LOCAL_ROUTER", "0") == "1"
# nki2 with the local router: the routing in its own small all-gather ahead of the rows (tables under the row gather;
# the packed [rows | routing] gather was 0.5 ms slower, j368). Default with the local router: on
PREFILL_SPLIT_GATHER = _os.environ.get("ERGO_MOE_PREFILL_SPLIT_GATHER", "1") == "1"
# nki2: batch-independent accumulation order (expert e -> LNC program e % 2; `moe.prefill_tables_dev(det=True)`):
# a token's MoE output does not depend on the other rows of the step (j326); on by default (j330: no cost at SP 4096
# rows, finite); env ERGO_MOE_PREFILL_DET=0 -> the interleaved item order
PREFILL_DET = _os.environ.get("ERGO_MOE_PREFILL_DET", "1") == "1"
# nki2 with det tables: no plane zeroing (first route written, later ones added; untouched rows selected away).
# With the local router + split gather the layer is ~0.5 ms faster at SP 4096 rows (j368 / j374: 7.5 -> 7.0 ms).
# OFF by default (and the local router) until the device equality check / a gate (gated profiles): env =1
PREFILL_NOZERO = _os.environ.get("ERGO_MOE_PREFILL_NOZERO", "0") == "1"
# nki2: the prefill kernel gathers the next item's token rows while the current one computes (ERGO_MOE_PREFILL_XPF=1,
# A/B; bitwise the same result)
PREFILL_XPF = _os.environ.get("ERGO_MOE_PREFILL_XPF", "0") == "1"
# nki2: E4M3 activations - rows quantized per row before the DP gather (half its bytes) and consumed by the kernel's
# double_row up projection (relaxed numerics: fr gate; env ERGO_MOE_PREFILL_FP8_X=1, off). FP8X_U8: the FP8 rows
# gathered as uint8 bits (env ERGO_MOE_FP8X_U8=0 -> gather the float8 tensor itself)
PREFILL_FP8_X = _os.environ.get("ERGO_MOE_PREFILL_FP8_X", "0") == "1"
FP8X_U8 = _os.environ.get("ERGO_MOE_FP8X_U8", "1") == "1"
# moe_decode=nki: the group's rows and their row mask in ONE all-gather (bf16 [R, H + 32]; the mask is 0 / 1, exact)
# instead of two (C1 B1: the gathers are latency-bound, ~one collective per layer saved; env ERGO_MOE_DEC_GATH1=0 off)
DECODE_GATH1 = _os.environ.get("ERGO_MOE_DEC_GATH1", "1") == "1"
# moe_decode=nki: the [routed | shared] reduction in bf16 (half the bytes of fp32; env ERGO_MOE_DEC_RED_BF16=1)
DECODE_RED_BF16 = _os.environ.get("ERGO_MOE_DEC_RED_BF16", "0") == "1"
# moe_decode=nki: E4M3 activations in the EP decode kernel (TensorE double_row; relaxed numerics, ~2-3 % relative
# error per expert output; whole-expert long-run layouts only; env ERGO_MOE_FP8_ACT=1, off by default)
DECODE_FP8_ACT = _os.environ.get("ERGO_MOE_FP8_ACT", "0") == "1"
# ... on the up projection only (x quantized once, bf16 + ctile down; env ERGO_MOE_FP8_UP=1, off; relaxed numerics)
DECODE_FP8_UP = _os.environ.get("ERGO_MOE_FP8_UP", "0") == "1"
# moe_decode=nki: router + tables and the EP decode kernel as ONE NKI call (`moe_ep_decode_fused`; env
# ERGO_MOE_FUSED_EP=1, off until device-checked; j311: -5 us per layer). 2: + per-program table sets (no core
# barriers on the tables) and the router's x^T reused by the EP item loop (no second x load / transposes)
DECODE_FUSED_EP = int(_os.environ.get("ERGO_MOE_FUSED_EP", "0") or 0)
# moe_decode=nki: TensorE column tiling in the EP decode kernel (ctile 2 / 4 K blocks in parallel PE column quadrants
# for <= 64 / 32 tokens; nkilib mlp_tkg's trick). Default 2: j334 / j336 -30 to -54 us per decode layer, j350 C1 gate
# passed (B1 p50 40 -> 38 ms, tokens unchanged); env ERGO_MOE_CTILE=1 -> untiled
DECODE_CTILE = int(_os.environ.get("ERGO_MOE_CTILE", "2"))
# ... with the quadrants by output chunk (no partial-sum adds; env ERGO_MOE_CTC=1, A/B)
DECODE_CTC = _os.environ.get("ERGO_MOE_CTC", "0") == "1"
# moe_decode=nki: the largest row count per DP group that runs the NKI decode MoE (above it: the prefill paths -
# nki1 / nki2 / the torch dense body). 16 by default. C32 batched verify: 32 with ERGO_MOE_DECODE_1PASS=1 (one
# routed-weight pass per 128 gathered rows; j417 per layer R 16 / 32: 0.78 / 1.09 ms vs nki2 1.11 / 1.32, chunked
# 1.63 / 3.30); R 64 is nki2's (1.32 ms vs one-pass 2.23). env ERGO_MOE_DECODE_MAX_ROWS
DECODE_MAX_ROWS = int(_os.environ.get("ERGO_MOE_DECODE_MAX_ROWS", "16"))
# routing diagnostics (opt-in): ERGO_MOE_DUMP_IDS=<dir> -> every decode MoE layer call (fused router path, per layer
# and in blocks) appends [n_items, item slot 0..6] of THIS rank to a device ring (an in-region input mutation, like the
# KV pools); every rank flushes its rings to <dir>/rank<r>.pt every DUMP_FLUSH host calls and at exit
DUMP_DIR = _os.environ.get("ERGO_MOE_DUMP_IDS", "")
DUMP_RING, DUMP_FLUSH = 8192, 64


def moe_prefill_dense_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k: int, scaling: float, W: int, gath,
                           red, red_bf16: bool = False, planes_bf16: bool = False, ar=None, rm_all=None):
    """The NKI prefill MoE layer in ONE region with the DENSE combine (moe_prefill=nki2; j174: the all-to-all +
    owner sum + all-gather of option A cost more than a world reduce-scatter): residual + ffn_norm + torch router,
    work tables on device, the prefill kernel adds every weighted route row into per-token fp32 planes, and the
    routed partial rides the shared expert's world reduction ([routed | shared], as in decode). Static shapes (W
    only), no capacity, any routing skew."""
    from merlin.serving.ergo.neuron.ops import moe
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    NO = _no()
    MM, eps = NO.MM, NO.eps_g()
    import math
    xk, t_pre = None, None
    if PREFILL_NKI_ROUTER and "gate_b" in L and top_k == 8 and abs(scaling - math.sqrt(8.0)) < 1e-6:
        # NKI router over all gathered rows (j229: the torch router 2 ms/layer at SP); its top-8 / sqrt(8) are Ergo's
        x1 = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
        hl = NO._rms(x1, n["ffn_norm"], eps).to(MM)
        if PREFILL_FP8_X:
            # E4M3 rows (per-row scale) gathered instead of bf16 (half the bytes of the 2.2 ms gather, j359 / j366)
            # and fed to the kernel's double_row up projection; the routing (own rows, bf16) and the row scales
            # come first in a small gather and are consumed by the tables before the row gather is issued (no
            # collective output read after a later collective); the shared expert uses the dequantized rows
            w8l, idsl = MD._kern("router_rows")[2](hl, L["gate_b"], L["bias_r"])
            Rl = hl.shape[0]
            sxl = hl.float().abs().amax(-1, keepdim=True).clamp_min(1e-30) / 240.0
            x8l = (hl.float() / sxl).to(torch.float8_e4m3fn)
            rmc = rmask.float().reshape(-1, 1) if rm_all is None else hl.new_zeros(Rl, 1, dtype=torch.float32)
            rg = gath(torch.cat([idsl.float(), w8l.float(), sxl, rmc, hl.new_zeros(Rl, 14, dtype=torch.float32)],
                                dim=1))
            rm = rg[:, 17:18] if rm_all is None else rm_all
            ids = torch.where(rm.view(-1, 1) > 0, rg[:, 0:8].to(torch.int32), torch.full_like(idsl[:1], -1))
            w8 = rg[:, 8:16] * rm.view(-1, 1)
            sx = rg[:, 16:17].contiguous()
            t_pre = moe.prefill_tables_dev(ids, w8, None, None, None, L["local"], 0, 1, W, 0, det=PREFILL_DET,
                                           nozero=PREFILL_NOZERO)
            x8 = (gath(x8l.view(torch.uint8)).view(torch.float8_e4m3fn) if FP8X_U8 else gath(x8l))
            h = (x8.float() * sx).to(MM)  # (dequantized rows: the shared expert)
            xk = x8
        rm = (gath(rmask) if rm_all is None else rm_all) if not PREFILL_FP8_X else rm
        if PREFILL_FP8_X:
            pass
        elif PREFILL_LOCAL_ROUTER:
            # route the group's OWN rows (the router is per row: 1/dp of the work, j359: 0.52 ms at 4096 rows) and
            # gather [rows | ids | weights] in one all-gather (ids < 256 and the bf16-rounded weights are exact in
            # bf16) - same routing as routing the gathered rows
            w8l, idsl = MD._kern("router_rows")[2](hl, L["gate_b"], L["bias_r"])
            Hd_ = hl.shape[1]
            if PREFILL_SPLIT_GATHER:  # the small routing gather first, then the rows: the tables can run under the
                #                         big row gather (collectives wait at first use inside a region)
                rg = gath(torch.cat([idsl.to(MM), w8l.to(MM), hl.new_zeros(hl.shape[0], 16)], dim=1))
                hp = gath(hl)
                h = xk = hp
                ids = rg[:, 0:8].float().to(torch.int32)
                w8 = rg[:, 8:16].float()
            else:
                pk = torch.cat([hl, idsl.to(MM), w8l.to(MM), hl.new_zeros(hl.shape[0], 16)], dim=1)
                hp = gath(pk)
                h, xk = hp[:, :Hd_], hp  # (h a view: the kernel reads the rows from hp itself, x_cols=H)
                ids = hp[:, Hd_:Hd_ + 8].float().to(torch.int32)
                w8 = hp[:, Hd_ + 8:Hd_ + 16].float()
        else:
            h = gath(hl)
            w8, ids = MD._kern("router_rows")[2](h, L["gate_b"], L["bias_r"])
        if not PREFILL_FP8_X:
            w8 = w8 * rm.view(-1, 1)
            ids = torch.where(rm.view(-1, 1) > 0, ids, torch.full_like(ids, -1))  # padding rows route nowhere
    else:
        x1, h, w8, ids = NO.moe_pre_body(x, a, n, None, None, gate, rmask, kernel_router=False, top_k=top_k,
                                         scaling=scaling, gath=gath)
    T, Hd = h.shape
    t = t_pre if t_pre is not None else moe.prefill_tables_dev(ids, w8, None, None, None, L["local"], 0, 1, W, 0,
                                                               det=PREFILL_DET, nozero=PREFILL_NOZERO)
    xk = h if xk is None else xk
    nz = PREFILL_NOZERO and "slot_first" in t  # det tables: first route written, no plane zeroing
    planes = MD._kern("ep_prefill")[2](xk, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], t["item_e"],
                                       t["item_src"], t["n_items"], dn_qb=bool(L.get("lr")), slot_w=t["slot_w"],
                                       planes_bf16=planes_bf16, x_exact=True,  # (x_cols: only for the packed buffer)
                                       x_cols=Hd if xk.shape[1] != Hd else 0, xpf=PREFILL_XPF,
                                       **(dict(x_scale=sx) if t_pre is not None else {}),
                                       **(dict(slot_first=t["slot_first"]) if nz else {}))
    pv = planes.view(-1, T + 1, Hd)
    if nz:  # rows no route touched are stale: select, never multiply (NaN-safe)
        tch = t["touched"]
        routed = (torch.where(tch[:, 0:1] > 0, pv[0, :T].float(), torch.zeros_like(h, dtype=torch.float32))
                  + torch.where(tch[:, 1:2] > 0, pv[1, :T].float(), torch.zeros_like(h, dtype=torch.float32)))
    else:
        routed = pv[0, :T].float() + pv[1, :T].float()
    # red_bf16: bf16 end to end (j229: reduction 3.6 -> 2.3 ms per layer at SP)
    f = _combine(routed, x1, h, n, sh_up_T, sh_down, red=red, ar=ar, eps=eps, bf16=red_bf16)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x1, n["post_ffn_residual"])


def kl_prefill_dense(ops, i: int, x, a):
    c, Ld, Lk = ops.cfg, ops.L[i], ops._nki_L[i]
    T = ops.dp * x.shape[0]
    W, _ = prefill_capacity_static(T, ops.e_per, ops.layout.moe_ep, 1)
    return ops._timed("moe_nki_pre2", ops.r_moe_pre2, x, a, Ld["n"], Ld["gate"], ops.rmask, Lk, Ld["sh_up_T"],
                      Ld["sh_down"], top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor, W=W,
                      gath=ops.coll.gath, red=ops.coll.red, red_bf16=DENSE_RED_BF16, planes_bf16=DENSE_PLANES_BF16,
                      ar=ops.coll.ar, rm_all=ops.rmask_all)


def prefill_consts(ops, R: int) -> dict:
    """Per chunk size R: owner / own / own_valid / perm (host-built once, on the device) and the static W, C."""
    cache = ops.__dict__.setdefault("_kl_pre", {})
    if R not in cache:
        lay, world, tp, dp = ops.layout, ops.layout.moe_ep, ops.layout.attn_tp, ops.dp
        T = dp * R
        if dp > 1:
            q = torch.arange(T)
            owner = (q // R) * tp + (q % R) % tp
            t_idx = lay.attn_coords(ops.rank)[2]
            n_own = -(-R // tp)
            own = ops.g * R + torch.arange(t_idx, R, tp)
            pad = ops.g * R
            perm = torch.tensor([(j % tp) * n_own + j // tp for j in range(R)])
            grp = "attn_tp"
        else:
            owner = torch.arange(T) % world
            n_own = -(-T // world)
            own = torch.arange(ops.rank, T, world)
            pad = 0
            perm = torch.tensor([(j % world) * n_own + j // world for j in range(T)])
            grp = "moe_ep"
        nr = own.numel()
        own_valid = (torch.arange(n_own) < nr).float()
        own = torch.cat([own, own.new_full((n_own - nr,), pad)])
        W, C = prefill_capacity_static(T, ops.e_per, world, n_own)
        d = ops.dev
        cache[R] = dict(owner=owner.to(d), own=own.to(d), own_valid=own_valid.to(d), perm=perm.to(d),
                        rank_t=torch.tensor(ops.rank, dtype=torch.int64, device=d), W=W, C=C, grp=grp)
    return cache[R]


def kl_prefill_one_region(ops, i: int, x, a):
    c, Ld, Lk = ops.cfg, ops.L[i], ops._nki_L[i]
    k = prefill_consts(ops, x.shape[0])
    return ops._timed("moe_nki_pre1", ops.r_moe_pre1, x, a, Ld["n"], Ld["gate"], ops.rmask, Lk, k["own"],
                      k["own_valid"], k["owner"], k["perm"], k["rank_t"], Ld["sh_up_T"], Ld["sh_down"],
                      top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor, world=ops.layout.moe_ep,
                      W=k["W"], C=k["C"], gath=ops.coll.gath, a2a=ops.coll.a2a, ag=ops.coll.ag, red=ops.coll.red,
                      own_group=k["grp"])
