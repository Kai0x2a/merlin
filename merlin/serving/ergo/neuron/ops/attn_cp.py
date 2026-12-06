"""Context-parallel (split-K / flash-decoding across ranks) decode attention for Ergo's global layers.

A global layer's pages are dealt round robin over the c ranks of a CP group (page j of a sequence on rank j % c,
docs/INTERFACES.md "Attention kernel API"). Each rank attends the step's queries (all Q heads of its KV group) over
its own pages only and returns the partial result with its softmax statistics; `merge` combines the c partials
exactly (log-sum-exp merge). The engine moves the partials between ranks (all-gather of [B, H, D] + 2 x [B, H]).

On a rank the pages it holds of a sequence are, in global order, a prefix-closed set: every local page before the
one holding the current position is full. So the rank's valid keys are the first `n_local(p)` slots of its local
page table, and the kernel's position mask (keys < pos) applies with pos = n_local. The new token's K/V is written
by its owner (rank (p // PAGE) % c) before attention, so attention needs no "active" token (its mask is all zero).

`decode_partial_kernel` (NKI, nkilib attention_tkg with the CP statistics export) -> unnormalised output
`o_un` [B, H, D, 1] (bf16), running max `m` and sum `l` [B * H, 1] fp32 (m is the max of the scaled logits; a row
with no valid key has l == 0). `merge(parts)` -> normalised [B, H, D] fp32.
"""

from __future__ import annotations

import torch

from . import attn_ref as R


def n_local(pos: torch.Tensor, rank: int, c: int) -> torch.Tensor:
    """Number of positions <= pos (the token itself included) held by `rank` of a CP group of c ranks."""
    t = pos + 1  # tokens in [0, pos]
    full_pages = t // R.PAGE
    rem = t % R.PAGE
    pages_before = (full_pages - rank + c - 1) // c  # full pages j < full_pages with j % c == rank
    pages_before = torch.clamp(pages_before, min=0)
    partial = torch.where(full_pages % c == rank, rem, torch.zeros_like(rem))
    return pages_before * R.PAGE + partial


def local_table(table: torch.Tensor, rank: int, c: int, n: int) -> torch.Tensor:
    """Global positional table [B, N] -> this rank's local table [B, n] (pages j % c == rank, in order; -1 pad)."""
    loc = table[:, rank::c]
    out = torch.full((table.shape[0], n), -1, dtype=torch.int32)
    k = min(n, loc.shape[1])
    out[:, :k] = loc[:, :k].int()
    return out


def decode_partial_kernel(qT, v_zero, K_cache, V_cache, pages, pos_ids, active_mask):
    """qT [D, B*H] bf16: queries (QK-normed, roped, scaled by 1/sqrt(D)), column b*H + h; v_zero [B, 1, 1, D] bf16
    zeros (the unused active-token V); K_cache/V_cache [num_pages, PAGE, D]; pages [B, S_ctx/PAGE] int32 local
    table; pos_ids [B, 1] fp32 = n_local; active_mask [1, B, H, 1] uint8 zeros.
    Returns (o_un [B, H, D, 1] bf16, m [B*H, 1] fp32, l [B*H, 1] fp32)."""
    import nki.isa as nisa
    import nki.language as nl
    from ._nkl import nkl

    _tkg = nkl("core.attention.attention_tkg")
    AttnTKGConfig, attention_tkg = _tkg.AttnTKGConfig, _tkg.attention_tkg
    create_auto_alloc_manager = nkl("core.utils.allocator").create_auto_alloc_manager
    get_verified_program_sharding_info = nkl("core.utils.kernel_helpers").get_verified_program_sharding_info

    D, BH = qT.shape
    B = pages.shape[0]
    H = BH // B
    s_ctx = pages.shape[1] * K_cache.shape[1]
    sbm = create_auto_alloc_manager()
    sbm.open_scope()
    q_sb = sbm.alloc_stack((D, BH), dtype=qT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(q_sb, qT)
    k_sb = sbm.alloc_stack((D, B), dtype=qT.dtype, buffer=nl.sbuf)
    nisa.memset(k_sb, value=0.0)
    out = nl.ndarray((B, H, D, 1), dtype=qT.dtype, buffer=nl.shared_hbm)
    m_out = nl.ndarray((BH, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    l_out = nl.ndarray((BH, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    cfg = AttnTKGConfig(bs=B, q_head=H, s_active=1, curr_sprior=s_ctx, full_sprior=s_ctx, d_head=D,
                        block_len=K_cache.shape[1], tp_k_prior=True, strided_mm1=False, use_pos_id=True,
                        fuse_rope=False, use_gpsimd_sb2sb=True, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False,
                        enable_fa_s_prior_tiling=True, return_cp_softmax_stats=True)
    pmax = nl.tile_size.pmax
    # statistics are per program: with LNC batch sharding each program holds B/2 batches (as attention_block_tkg)
    is_batch_sharded = nkl("core.attention.attention_tkg_utils").is_batch_sharded

    _, n_prgs, _ = get_verified_program_sharding_info("decode_partial", (0, 1), 2)
    bqs = BH // 2 if (n_prgs > 1 and is_batch_sharded(B, H, 1, s_ctx, pmax)) else BH
    st_shape = (min(bqs, pmax), (bqs + pmax - 1) // pmax)
    stats = {"fa_running_max": sbm.alloc_stack(st_shape, dtype=nl.float32, buffer=nl.sbuf),
             "fa_running_sum": sbm.alloc_stack(st_shape, dtype=nl.float32, buffer=nl.sbuf)}
    attention_tkg(q=q_sb, k_active=k_sb, v_active=v_zero, k_prior=K_cache, v_prior=V_cache, mask=active_mask,
                  out=out, cfg=cfg, sbm=sbm, rope_pos_ids=pos_ids, active_blocks_table=pages,
                  cp_softmax_stats_out=stats)
    atp = stats["atp"]
    neg = stats["max_negated"]
    bqh = atp.s_active_bqh  # rows this program holds statistics for
    off = atp.bs_prg_id * bqh if atp.bs_n_prgs > 1 else 0
    if atp.sprior_n_prgs == 1 or atp.sprior_prg_id == 0:  # s_prior-sharded programs hold identical stats
        tile = stats["fa_running_max"].shape[0]
        for t in range((bqh + tile - 1) // tile):
            n = min(tile, bqh - t * tile)
            mt = sbm.alloc_stack((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
            if neg:
                nisa.tensor_scalar(dst=mt[:n], data=stats["fa_running_max"][:n, t:t + 1], op0=nl.multiply,
                                   operand0=-1.0)
            else:
                nisa.tensor_copy(mt[:n], stats["fa_running_max"][:n, t:t + 1])
            nisa.dma_copy(m_out[nl.ds(off + t * tile, n), :], mt[:n])
            nisa.dma_copy(l_out[nl.ds(off + t * tile, n), :], stats["fa_running_sum"][:n, t:t + 1])
    sbm.close_scope()
    return out, m_out, l_out


def merge(parts):
    """parts: [(o_un [B, H, D], m [B, H], l [B, H])] per rank -> normalised output [B, H, D] fp32."""
    m = torch.stack([p[1].float() for p in parts])  # [c, B, H]
    M = m.max(0).values
    M = torch.where(torch.isfinite(M), M, torch.zeros_like(M))
    w = torch.exp(m - M)  # [c, B, H]
    num = sum(wi[..., None] * p[0].float() for wi, p in zip(w, parts))
    den = sum(wi * p[2].float() for wi, p in zip(w, parts))
    return num / den[..., None]
