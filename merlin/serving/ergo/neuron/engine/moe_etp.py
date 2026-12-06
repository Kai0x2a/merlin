"""Expert-TP MoE for the engine (C1 layouts: moe_ep x moe_tp ranks, e.g. EP8 x ETP8 on 64 cores; owner: moe agent).

Every rank holds E_L = 256 / moe_ep whole-expert ROUTING (its ep cell's experts) but only a 1/moe_tp slice of each
expert's intermediate (up columns / down rows of `shards-v1-c1`). A token's expert output is
    y = rmsnorm(sum over the moe_tp cell of h @ up_slice -> relu^2 -> @ down_slice * down_scale) * expert_norm
so the cell sums the un-normalised partials BEFORE the norm (`tp_ar`, an all-reduce over the moe_tp group), then
every rank of the cell holds the same normalised, weighted sum of its ep cell's experts. The rest of the layer is the
engine's: [routed / moe_tp | shared partial] go through one world reduction (`red`), so the routed part is counted
once per ep cell.

Bodies (compiled as regions by `NeuronOps`):
  ffn_moe_etp_body      torch reference (prefill and decode), dense over the rank's expert slices
  moe_etp_decode_body   NKI decode: router kernel + work tables (one call) -> `moe_ep_decode(finish=False)` ->
                        tp_ar of the compact plane -> `route_finish` -> shared expert -> red
"""
from __future__ import annotations

import torch


def _no():
    from . import neuron_ops as NO
    return NO


def ffn_moe_etp_body(x, a, n, gate, ups, ups_s, downs, downs_s, enorm, sh_up_T, sh_down, e0, rmask, *, eps, top_k,
                     scaling, gath, red, tp_ar, moe_tp: int):
    """Torch expert-TP MoE layer (the functional reference of the C1 layouts)."""
    NO = _no()
    MM = NO.MM
    x = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    hf = gath(NO._rms(x, n["ffn_norm"], eps))
    rmask = gath(rmask)
    h = hf.to(MM)
    sc = torch.sigmoid(h.float() @ gate.float())
    ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices
    w = sc.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float() * rmask
    ys = []
    for j in range(ups.shape[0]):  # the rank's slices of its ep cell's experts, dense over all rows
        up = ups[j].to(MM) * ups_s[j].to(MM)
        down = downs[j].to(MM) * downs_s[j].to(MM)
        ys.append((torch.relu((h @ up).float()).square().to(MM) @ down).float())
    Y = tp_ar(torch.stack(ys))                                   # full (un-normalised) expert outputs [E_L, T, H]
    routed = torch.zeros_like(hf)
    for j in range(ups.shape[0]):
        wj = (w * (ids == e0 + j).float()).sum(-1, keepdim=True)
        routed = routed + NO._rms(Y[j], enorm[j], eps) * wj
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    both = red(torch.cat([routed * (1.0 / moe_tp), sh], dim=-1))
    Hd = routed.shape[1]
    f = both[:, :Hd] + NO._rms(both[:, Hd:], n["shared_norm"], eps)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


TABLE_NAMES = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")


def moe_etp_decode_body(x, a, n, rmask, L, sh_up_T, sh_down, *, gath, red, tp_ar, moe_tp: int):
    """NKI expert-TP decode MoE layer in ONE region. L: `etp_layer_weights` (kernel layouts + router + local_rep).
    Padded rows (rmask 0) route nowhere (no work items)."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    NO = _no()
    MM, eps = NO.MM, NO.eps_g()
    x = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    h = gath(NO._rms(x, n["ffn_norm"], eps).to(MM))            # rows of every DP group
    rmask = gath(rmask)
    T, Hd = h.shape
    E_L = L["local"].shape[0]
    RC = min(128, min(E_L, 8) * T)
    tb = dict(zip(TABLE_NAMES, MD._kern("router")[2](h, L["gate_b"], L["bias_r"], local_rep=L["local_rep"], RC=RC,
                                                       rmask=rmask.float().reshape(T, 1).contiguous())))
    xa = torch.cat([h, h.new_zeros(1, Hd)])
    from .moe_kl import DECODE_CTILE  # noqa: F401  (read per call: benches set it)
    from . import moe_kl as _MK
    ckw = dict(ctile=_MK.DECODE_CTILE) if _MK.DECODE_CTILE > 1 and T <= 128 // _MK.DECODE_CTILE else {}
    plane = MD._kern("ep_decode")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"],
                                     tb["item_src"], tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"],
                                     tb["row_slot"], allrows=True, finish=False, **ckw)
    plane = tp_ar(plane)
    routed = MD._kern("route_finish")[2](plane, L["ds"], L["nw"], tb["row_tok"], tb["row_w"], tb["row_slot"], T=T)
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    both = red(torch.cat([routed * (1.0 / moe_tp), sh], dim=-1))
    f = both[:, :Hd] + NO._rms(both[:, Hd:], n["shared_norm"], eps)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def etp_layer_weights(ups, ups_s, downs, downs_s, enorm, gate, bias, local_experts, device) -> dict:
    """Kernel-layout tensors of one layer for `moe_etp_decode_body`, from the rank's canonical expert slices
    (ups [E_L, H, I_l], ups_s [E_L, I_l], downs [E_L, I_l, H], downs_s [E_L, H], enorm [E_L, H]; CPU tensors)."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.ops.moe_tables_nki import local_rep
    E_L = ups.shape[0]
    Lk = MD.ep_layer_weights(ups, ups_s, downs, downs_s, enorm, gate.to(torch.bfloat16), bias, list(range(E_L)))
    Lk["local"] = torch.as_tensor(local_experts, dtype=torch.int64)
    Lk["local_rep"] = local_rep(Lk["local"])
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in Lk.items()}


# ------------------------------------------------------------------------------------------------ engine hooks
def moe_shard_rank(layout, rank: int) -> int:
    """The shard rank whose expert slices this rank serves: shard dirs number expert-TP ranks linearly
    (rank = ep * moe_tp + tp, `shards-v1-c1` ranks[r].moe_coords); `moe_cells = "chipstride8"` places the cells
    differently, so rank r reads the MoE entries of the shard rank with its (ep, tp)."""
    ep, tp = layout.moe_coords(rank)
    return ep * layout.moe_tp + tp


def etp_slices(ex, layout, rank: int, inter: int):
    """[(up [H, I*], up_s [I*], down [I*, H], down_s [H])] of the rank's ep-cell experts -> its intermediate slices.
    Real expert-TP shards are already sliced (I* = I / moe_tp); full experts (synthetic weights) are cut here."""
    _, tp = layout.moe_coords(rank)
    out = []
    for up, us, dn, ds in ex:
        if layout.moe_tp > 1 and up.shape[1] == inter:  # a whole expert (`inter` = config moe_intermediate_size)
            il = inter // layout.moe_tp
            sl = slice(tp * il, (tp + 1) * il)
            up, us, dn = up[:, sl].contiguous(), us[sl].contiguous(), dn[sl].contiguous()
        out.append((up, us, dn, ds))
    return out


def etp_layer(ops, i: int, x, a):
    """NeuronOps.layer for an MoE layer under moe_tp > 1: the NKI decode region (moe_impl nki / nki_decode, rows
    <= 16) or the torch expert-TP region."""
    c, Ld = ops.cfg, ops.L[i]
    impl = ops.options.get("moe_impl")
    coll, mtp = ops.coll, ops.layout.moe_tp
    tp_ar = lambda t: coll.ar(t, "moe_tp")  # noqa: E731
    if impl in ("nki", "nki_decode") and x.shape[0] <= 16 and nki_rows_fit(ops, x.shape[0]):
        Lk = _etp_weights(ops, i)
        return ops._timed("moe_etp_dec", ops.r_moe_etp_dec, x, a, Ld["n"], ops.rmask, Lk, Ld["sh_up_T"], Ld["sh_down"],
                          gath=coll.gath, red=coll.red, tp_ar=tp_ar, moe_tp=mtp)
    return ops._timed("ffn_moe_etp", ops.r_moe_etp, x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"],
                      Ld["downs_s"], Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], ops.e0_t, ops.rmask,
                      eps=c.rms_norm_eps, top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
                      gath=coll.gath, red=coll.red, tp_ar=tp_ar, moe_tp=mtp)


def nki_rows_fit(ops, R: int) -> bool:
    """The NKI decode region keeps every local route of the step in one 128-row compact plane: dp * R rows times
    min(E_L, 8) local routes each must fit (else the torch expert-TP path; C1 with E_L 32: up to 16 gathered rows)."""
    return ops.dp * R * min(ops.e_per, 8) <= 128


def _etp_weights(ops, i: int) -> dict:
    """Kernel-layout weights of layer i (built once per layer, kept on the device)."""
    cache = ops.__dict__.setdefault("_etp_L", {})
    if i not in cache:
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        MD.build_kernels()
        Ld = ops.L[i]
        up, us, dn, ds = (Ld[k].cpu() for k in ("ups", "ups_s", "downs", "downs_s"))
        cache[i] = etp_layer_weights(up, us, dn, ds, Ld["enorm"].cpu(), Ld["gate"].cpu(), Ld["n"]["router_bias"].cpu(),
                                     list(range(ops.e0, ops.e0 + ops.e_per)), ops.dev)
    return cache[i]


def block_moe(x, a, Ld, rmask, e0, *, eps, top_k, scaling, ar, gath, red, moe_tp: int, nki: bool, rm_all=None,
              ax_all=None, own=None):
    """block_body's MoE layer under moe_tp > 1 (`Ld["etp"]`: kernel-layout weights when nki)."""
    if ax_all is not None:  # the decode world-AR input (moe_kl.moe_decode_kl_body) is EP-only for now
        raise NotImplementedError("moe_etp.block_moe: ax_all (decode world all-reduce input) not supported")
    tp_ar = lambda t: ar(t, "moe_tp")  # noqa: E731
    if nki:
        return moe_etp_decode_body(x, a, Ld["n"], rmask, Ld["etp"], Ld["sh_up_T"], Ld["sh_down"], gath=gath, red=red,
                                   tp_ar=tp_ar, moe_tp=moe_tp)
    return ffn_moe_etp_body(x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"], Ld["downs_s"], Ld["enorm"],
                            Ld["sh_up_T"], Ld["sh_down"], e0, rmask, eps=eps, top_k=top_k, scaling=scaling, gath=gath,
                            red=red, tp_ar=tp_ar, moe_tp=moe_tp)


def block_moe_args(ops, layers, ws, x) -> dict:
    """NeuronOps.block kwargs for expert-TP MoE layers (adds the kernel weights to `ws` on the NKI decode path)."""
    impl = ops.options.get("moe_impl")
    R = x.shape[0] if x is not None else ops.a_out.shape[0] - 1
    nki = impl in ("nki", "nki_decode") and R <= 16 and nki_rows_fit(ops, R)
    if nki:
        for i, w in zip(layers, ws):
            if ops.cfg.is_moe(i):
                w["etp"] = _etp_weights(ops, i)
    return dict(moe_fn=block_moe, moe_kw=(("moe_tp", ops.layout.moe_tp), ("nki", nki)))
