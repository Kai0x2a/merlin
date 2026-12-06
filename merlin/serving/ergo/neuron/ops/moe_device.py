"""Device composition of the MoE layer ops for the engine (`ops.moe`), EP layouts. Torch + NKI kernels, static shapes,
usable inside compiled regions; `coll` is the engine's `Coll` (ar / a2a / ag by group name). See docs/INTERFACES.md
"MoE kernel API".

Weights per MoE layer and rank (`ep_layer_weights`): the rank's E_L local experts in the kernels' layouts + the
replicated router (blocked gate, replicated bias).

  decode (C32, EP64, all-gather dispatch):  `moe_decode_ep(x_all, w, ids, L, ...)` -> per-token fp32 partial [T, H]
      (the caller reduce-scatters / all-reduces it over "moe_ep", adds the shared expert)
  prefill (option A):                       `moe_prefill_ep(x_all, w, ids, owner, own_tokens, L, coll, ...)` ->
      [T_own, H] fp32 routed sums for the tokens this rank owns
  router:                                   `route(x, L)` -> (w [T, 8] fp32 bf16-exact, ids [T, 8] int32)
"""
from __future__ import annotations

import torch

from . import moe, moe_layout

_K = {}


def _kern(name):
    """wrap_nki(nki.jit(kernel)) built once (defining an nki.jit kernel while dynamo traces fails)."""
    if name not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if name == "ep_decode":
            from .moe_ep_nki import moe_ep_decode as f
        elif name == "ep_decode_fused":
            from .moe_ep_nki import moe_ep_decode_fused as f
        elif name == "route_finish":
            from .moe_ep_nki import route_finish as f
        elif name == "ep_prefill":
            from .moe_prefill_nki import moe_ep_prefill as f
        elif name == "owner_sum":
            from .moe_combine_nki import route_owner_sum_gather as f
        elif name == "router":
            from .moe_router_nki import ergo_router as f
        elif name == "router_rows":
            from .moe_router_nki import ergo_router_rows as f
        elif name == "ep_tables":
            from .moe_tables_nki import ep_tables_kernel as f
        elif name == "dma_probe":  # (bench only)
            from .moe_dma_probe import dma_probe as f
        else:
            raise KeyError(name)
        _K[name] = wrap_nki(nki.jit(f))
    return _K[name]


def build_kernels():
    """Call once at import / warm-up time, outside any traced region."""
    for n in ("ep_decode", "ep_decode_fused", "route_finish", "ep_prefill", "owner_sum", "router", "ep_tables", "router_rows"):
        _kern(n)


def ep_layer_weights(up, up_scale, down, down_scale, expert_norm, gate, bias, local_experts) -> dict:
    """Canonical per-layer arrays (docs/INTERFACES.md "Expert weight format") -> this rank's kernel tensors (CPU;
    move with .to(device)). local_experts: the rank's global expert ids (EP: rank r holds r*E_L .. r*E_L+E_L-1)."""
    u, us, d, dsc = moe_layout.ep_shard(up, up_scale, down, down_scale, local_experts)
    lr = u.shape[2] // 2 >= 1024  # whole experts: long-run DMA layouts (j105: 150 -> 142-149 us per item)
    ka = moe_layout.kernel_args(u, us, d, dsc, nprog=2, qblocked=lr)
    # up_sc: the canonical up scales [E_L, I] fp32, kept for the torch MoE on the kernel copy (moe_kl.kl_experts)
    # instead of rebuilding them in-region from up_s2t (sqrt + int32 bit snap: wrong on device, engine2 j444 side
    # finding: torch MoE under ERGO_MOE_ONE_COPY wrong from the first step); 64 KiB per layer
    return dict(up=ka["up"], up_s2t=ka["up_s2t"], down=ka["down"], ds=dsc.float().contiguous(),
                up_sc=us.float().contiguous(),
                nw=expert_norm[torch.as_tensor(local_experts)].float().contiguous(),
                gate_b=moe.router_gate_blocked(gate), bias_r=moe.router_bias_rep(bias),
                local=torch.as_tensor(local_experts, dtype=torch.int64), lr=lr)


def route(x, L: dict):
    w8, ids = _kern("router")[2](x, L["gate_b"], L["bias_r"])
    return w8, ids


def consume_scratch(res):
    """(result, *scratch) from a kernel called with scratch_out=True -> result, with every scratch tensor kept live
    through the call: one element of each, made finite and weighted by a RUNTIME zero, is added to the result.
    KEEPALIVE "bits" (the old form): the element's integer bits x 0 - which the compiler can fold to a constant
    (j461: an output consumed only that way was dead code), so the scratch outputs may count as unused."""
    if not isinstance(res, (tuple, list)):
        return res
    out = res[0]
    z = None
    if KEEPALIVE == "rt":
        # runtime zero from the result itself (float x 0 is not foldable: out may hold NaN / Inf in general); the
        # scratch elements can be uninitialised (j309: 0 * inf = nan) - nan_to_num first
        zr = out.reshape(-1)[0:1].float() * 0.0
        for s in res[1:]:
            e = torch.nan_to_num(s.reshape(-1)[0:1].float(), nan=0.0, posinf=0.0, neginf=0.0) * zr
            z = e if z is None else z + e
        return out + z if z is not None else out
    for s in res[1:]:
        e = s.reshape(-1)[0:1]
        # scratch elements can be uninitialised (a compact plane row no route wrote): NaN / Inf would poison
        # out + 0 * e (0 * inf = nan; j309). The element's BITS times 0 as an integer are exactly 0 whatever they hold
        # (j323: a where / clamp version cost ~0.3 ms per layer on device)
        if e.is_floating_point():
            e = e.view(torch.int16 if e.element_size() == 2 else torch.int32)
        e = (e * 0).float()
        z = e if z is None else z + e
    return out + z if z is not None else out


import os as _os
# EP decode kernel returns its HBM scratch for the region to keep live (opt-in A/B: never cured j261, ~1 ms per C1
# step, and its keep-alive read uninitialised plane elements - j309); env ERGO_MOE_SCRATCH_OUT=1
SCRATCH_OUT = _os.environ.get("ERGO_MOE_SCRATCH_OUT", "0") == "1"
# consume_scratch keep-alive: "rt" (a finite scratch element x a runtime zero; default since the j503 C1 fr gate:
# A 0 / B 1 / C 17, decode neutral; j480: bitwise at C32 buckets, fr-restart scenario identical, cost 0; j488: kernel
# output identical to "bits", the C1 R 1 layer moves ~6.5e-4 by compile rounding) or "bits" (integer bits x 0: folds
# to a constant, j461 - the scratch outputs then count as unused); env ERGO_MOE_KEEPALIVE
KEEPALIVE = _os.environ.get("ERGO_MOE_KEEPALIVE", "rt")
# decode rows above one compact tile (T * min(E_L, 8) > 128) in ONE kernel pass per 128 rows (multi-tile epilogue)
# instead of chunks of 128 // min(E_L, 8) rows (each a full routed-weight pass). j417: T 64 / 128 layer 0.78 / 1.09 ms
# vs chunked 1.63 / 3.30 (j414); device output == chunked (R 32: 0 / 2.7e-9 relative). Off until an fr gate
DECODE_1PASS = _os.environ.get("ERGO_MOE_DECODE_1PASS", "0") == "1"


TABLES = "torch"  # decode tables: "torch" (moe.ep_tables_dev) or "nki" (moe_tables_nki.ep_tables_kernel, one call)


def decode_tables(ids, w, local, RC: int, local_rep=None, tables: str | None = None) -> dict:
    """ep_tables_dev outputs for the allrows decode kernel, built in-region by torch ops or by one NKI kernel."""
    if (tables or TABLES) == "nki":
        if local_rep is None:
            local_rep = local.to(torch.float32).view(1, -1).expand(128, -1).contiguous()
        names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
        out = _kern("ep_tables")[2](ids.to(torch.int32), w.float(), local_rep, RC=RC)
        return dict(zip(names, out))
    return moe.ep_tables_dev(ids.to(torch.int32), w, local.to(torch.int32), RC=RC)


def moe_decode_ep(x_all, w, ids, L: dict, tables: str | None = None, fp8_act: bool = False,
                  one_pass: bool | None = None, ctile: int = 1):
    """x_all [T, H] bf16 (all-gathered), w / ids [T, 8] -> this rank's routed partial [T, H] fp32.
    The compact route rows are at most 128 (one partition tile): when T * min(E_L, 8) could exceed it (e.g. 64 decode
    rows at 4 experts per rank with every row routed alike, the warm-up's repeated token), the rows go through the
    kernel in chunks of 128 // min(E_L, 8) (each chunk a full weight pass; static, decided by the shapes).
    one_pass (ERGO_MOE_DECODE_1PASS; off by default): chunks of up to 128 rows instead, the compact rows padded to a
    multiple of 128 (up to 512) and finished by the kernel's multi-tile epilogue - the routed weights are read once
    per 128 rows (C32 batched verify: 16 / 32 rows per group = T 64 / 128 in one pass instead of 2 / 4).
    ctile: the kernel's TensorE column tiling, applied to chunks of at most 128 // ctile rows."""
    T, H = x_all.shape
    E_L = L["local"].shape[0]
    one_pass = DECODE_1PASS if one_pass is None else one_pass
    step = 128 if one_pass else max(1, 128 // min(E_L, 8))
    if T > step:
        return torch.cat([moe_decode_ep(x_all[i:i + step], w[i:i + step], ids[i:i + step], L, tables, fp8_act,
                                        one_pass, ctile) for i in range(0, T, step)])
    RC = min(E_L, 8) * T  # a token has 8 routes: at most min(E_L, 8) local ones
    if RC > 128:  # (one_pass) whole 128-row tiles of the multi-tile epilogue
        RC = -(-RC // 128) * 128
        tables = "torch"  # (the NKI table kernel holds one tile)
    tb = decode_tables(ids, w, L["local"].to(ids.device), RC, L.get("local_rep"), tables)
    kw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
    if fp8_act and L.get("lr"):
        kw["fp8_act"] = True
    elif ctile > 1 and L.get("lr") and T <= 128 // ctile:
        kw["ctile"] = ctile
    if one_pass:  # allrows without the zero pad row
        xa, kw["x_pad"] = x_all.contiguous(), False
    else:
        xa = torch.cat([x_all, x_all.new_zeros(1, H)])
    out = _kern("ep_decode")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"],
                                tb["item_src"], tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"],
                                tb["row_slot"], allrows=True, scratch_out=SCRATCH_OUT, **kw)
    return consume_scratch(out)


def moe_prefill_ep(x_all, w, ids, owner, own_tokens, L: dict, coll, rank: int, world: int, W: int, C: int,
                   group: str = "moe_ep"):
    """Option-A prefill: x_all [T, H] bf16 all-gathered chunk, w / ids [T, 8] (global routing, identical on every
    rank), owner [T] (rank summing token t), own_tokens [T_own] -> (routed [T_own, H] fp32, overflow flag).
    W = item capacity of this rank, C = per (src, dst) route capacity. The prefill table builders (sort / scatter)
    do not compile in a Neuron region (j90): call them on the HOST (ids / w copied once per layer) and pass the
    tables in; `prefill_tables_host` does that."""
    T, H = x_all.shape
    E_L = L["local"].shape[0]
    loc = L["local"].to(ids.device)
    tb = moe.ep_prefill_tables(ids.long(), w, loc, W)
    a2 = moe.prefill_a2a_tables(ids.long(), w, owner, rank, E_L, world, C, tb["item_e"], tb["slot_tok"], loc,
                                own_tokens)
    xa = torch.cat([x_all, x_all.new_zeros(1, H)])
    send = _kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"],
                                  tb["item_src"], tb["n_items"], a2["slot_dst"], send_rows=world * C,
                                  dn_qb=bool(L.get("lr")))
    recv = coll.a2a(send[:world * C], group)
    out = _kern("owner_sum")[2](recv, a2["gidx"], a2["w_own"])
    return out, a2["overflow"]


def prefill_capacity(ids, owner, E_L: int, world: int, n_own: int) -> tuple[int, int]:
    """(W, C) of the option-A prefill tables for this chunk, identical on every rank (computed from the all-gathered
    routing). W (work items per rank) is the worst case E_L + ceil(T * min(8, E_L) / 128): items only cost table rows,
    and skewed routing (j165 warm-up: every row the same token -> the same 8 experts) overflowed the old 2x-average W
    (host IndexError on the hot ranks; the other ranks then failed the collectives setup). C (routes per (src, dst)
    rank pair, sizes the all-to-all) stays at 4x the average unless this chunk's busiest pair exceeds it; then the worst
    case n_own * min(8, E_L) (two shapes per chunk size, no route dropped)."""
    ids = ids.cpu().long()
    T, K = ids.shape
    kl = min(K, E_L)
    W = E_L + -(-T * kl // moe.PREFILL_ITEM_ROWS) + 1  # +1: both LNC programs run the same trip count (j188)
    C = int(max(64, -(-4 * (T * K / world ** 2) // 64) * 64))
    pair = (ids // E_L) * world + owner.cpu().long().view(T, 1)
    busiest = int(torch.bincount(pair.reshape(-1), minlength=world * world).max())
    if busiest > C:
        C = -(-n_own * kl // 64) * 64
    assert busiest <= C, (busiest, C)
    return W, C


def prefill_tables_host(ids, w, owner, own_tokens, local_experts, rank: int, world: int, W: int, C: int) -> dict:
    """Host-side (CPU) prefill tables: `ep_prefill_tables` + `prefill_a2a_tables` on CPU tensors (j90: not
    compilable on device). Returns the kernel / combine inputs (move them to the device)."""
    ids, w, owner, own = ids.cpu().long(), w.cpu().float(), owner.cpu().long(), own_tokens.cpu().long()
    loc = torch.as_tensor(local_experts).cpu().long()
    tb = moe.ep_prefill_tables(ids, w, loc, W)
    a2 = moe.prefill_a2a_tables(ids, w, owner, rank, loc.shape[0], world, C, tb["item_e"], tb["slot_tok"], loc, own)
    return dict(item_e=tb["item_e"], item_src=tb["item_src"], n_items=tb["n_items"], slot_dst=a2["slot_dst"],
                gidx=a2["gidx"], w_own=a2["w_own"], overflow=bool(a2["overflow"]))
