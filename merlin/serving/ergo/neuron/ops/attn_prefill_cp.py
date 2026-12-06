"""Context-parallel prefill attention for Ergo's global layers (the AgentX pattern: a few k new tokens on a 100k+
cached prefix), per rank of a CP group of c ranks holding a sequence's global pages round robin (page j on rank j % c).

Every rank of the group attends the chunk's queries (all 8 Q heads of the KV group; the engine all-gathers them from
the chunk's owner group) over **its own pages only**: its fully visible prefix pages (global page index < a / PAGE) and
its pages of the chunk itself (causal, positions mapped back to global by nkilib's round-robin KV-parallel mode). It
returns the rank's normalised partial output with its softmax statistics; `merge` combines the c partials exactly.
The chunk's K/V must already be written to its pages on their owner ranks (kv_write with slots -1 elsewhere).

`prefill_cp_partial_kernel(q [tq, Tq, D] bf16 (unscaled; Tq multiple of 128, row 0 at global position a, a multiple of
PAGE), K/V pools as [P, 1, PAGE, D] views, local_table [1, n] int32 (this rank's pages in global order: the visible
prefix pages, then the chunk's and beyond; pad with a valid page), prior_tokens [1, 1] = 128 * n_vis (this rank's
visible prefix pages), q_offset [1, 1] = a, rank [1, 1] = r, c)` -> (out [tq, Tq, D] bf16, neg_max [tq, Tq] fp32,
sum_recip [tq, Tq] fp32). Built on nkilib attention_segmented_cte in KV-parallel APC mode (as
attention_kv_parallel_segmented_cte drives it with a dynamic prefix); Q heads are split over the LNC2 programs.
"""

from __future__ import annotations

from . import attn_ref as R

PRIOR_SEG = 2048


def prefill_cp_partial_kernel(q, k_cache, v_cache, local_table, prior_tokens, q_offset, rank, c: int,
                              prior_seg: int = PRIOR_SEG):
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    from ._nkl import nkl

    seg = nkl("core.attention.attention_segmented_cte").attention_segmented_cte
    tq, Tq, D = q.shape
    _, n_prg, prg = get_verified_program_sharding_info("prefill_cp", (0, 1), 2)
    hp = tq // n_prg if tq % n_prg == 0 else tq
    h0 = prg * hp if hp < tq else 0
    out = nl.ndarray((tq, Tq, D), dtype=q.dtype, buffer=nl.shared_hbm)
    neg_max = nl.ndarray((tq, Tq), dtype=nl.float32, buffer=nl.shared_hbm)
    sum_recip = nl.ndarray((tq, Tq), dtype=nl.float32, buffer=nl.shared_hbm)
    if hp == tq and prg > 0:  # tq odd (1): program 0 does it all
        return out, neg_max, sum_recip
    qh = nl.ndarray((hp, Tq, D), dtype=q.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=qh, src=q[nl.ds(h0, hp), :, :])
    o, nm, sr = seg(qh, k_cache, v_cache, local_table, prior_tokens, block_size=R.PAGE, prior_seg_size=prior_seg,
                    scale=R.SCALE, tp_q=True, tp_out=False, num_q_heads=hp, kvp_q_offset=q_offset,
                    kvp_rank_id=rank, kvp_group_size=c, kvp_cp_offset_int=0, kvp_seg_block_offset_int=0,
                    kvp_prior_load_blocks=0, kvp_prior_fully_visible=True)
    nisa.dma_copy(dst=out[nl.ds(h0, hp), :, :], src=o.reshape((hp, Tq, D)))
    nisa.dma_copy(dst=neg_max[nl.ds(h0, hp), :], src=nm.reshape((hp, Tq)))
    nisa.dma_copy(dst=sum_recip[nl.ds(h0, hp), :], src=sr.reshape((hp, Tq)))
    return out, neg_max, sum_recip


def merge(parts):
    """parts: [(out [tq, T, D], neg_max [tq, T], sum_recip [tq, T])] per rank -> [tq, T, D] fp32."""
    import torch

    o = torch.stack([p[0].float() for p in parts])
    nm = torch.stack([p[1].float() for p in parts])
    sr = torch.stack([p[2].float() for p in parts])
    g = nm.min(0).values
    fac = torch.exp(g - nm) / sr
    fac = fac / fac.sum(0)
    return (fac[..., None] * o).sum(0)


def rank_args(table, a: int, Tq: int, rank: int, c: int, extra: int = 32):
    """Positional table of the sequence (all pages up to the chunk end) -> (local_table [1, n], prior_tokens,
    q_offset, rank) for this rank. a = page-aligned global position of query row 0."""
    import torch

    loc = table[rank::c]
    n_vis = len(range(rank, a // R.PAGE, c))
    n = n_vis + Tq // R.PAGE + extra
    lt = torch.full((n,), int(table[0]), dtype=torch.int32)
    k = min(n, len(loc))
    lt[:k] = loc[:k]
    return (lt.reshape(1, -1), torch.tensor([[n_vis * R.PAGE]], dtype=torch.int32),
            torch.tensor([[a]], dtype=torch.int32), torch.tensor([[rank]], dtype=torch.int32))


# ----------------------------------------------------------------------------------------------- flat form (v2)
#
# The KV-parallel path above runs ~1.4x slower per key than nkilib's plain kernels (j81: identical at c = 1). v2
# avoids it: on a rank, the keys it holds (its prefix pages + its pages of the chunk, in global order) gathered into one
# contiguous K / V [L, D] (kv_pages.page_gather_kernel; L = local slots, a bucket) are a list in which the keys visible
# to the query at global position p form a *prefix* of length n_local(p) (all of its pages before p's page, plus the
# part of p's page up to p if it holds it). So plain attention_cte with causal_mask=False and per-query bounds
# [0, n_local(a + i)) is exact; it returns the unnormalised output with its softmax statistics for the LSE merge.


def prefill_cp_flat_kernel(q, k, v, bound_min, bound_max):
    """q [tq, Tq, D] bf16 (pre-scaled by 1/sqrt(D): the bounded-range path requires scale 1), k / v [1, L, D] bf16 (the rank's local keys in global order, L multiple of 512),
    bound_min / bound_max [tq, Tq, 1] fp32 (0 / n_local(position of row i)).
    Returns (o_unnormalised [tq, Tq, D], neg_max [tq, 128, Tq/128], sum [tq, 128, Tq/128]) (nkilib attention_cte with
    cache_softmax + skip_output_normalization)."""
    from ._nkl import nkl

    cte = nkl("core.attention.attention_cte").attention_cte
    return cte(q, k, v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=False, cache_softmax=True,
               skip_output_normalization=True, bound_min=bound_min, bound_max=bound_max)


def flat_rank_args(table, a: int, Tq: int, tq: int, rank: int, c: int, L: int | None = None):
    """-> (local_pages [n] int32 (this rank's pages up to the chunk end, padded to L/PAGE with the first page),
    bound_min, bound_max [tq, Tq, 1] fp32, L)."""
    import torch

    from . import attn_cp as CP

    end_page = -(-(a + Tq) // R.PAGE)
    loc = table[rank:end_page:c]
    n = len(loc)
    if L is None:
        L = max(512, -(-n * R.PAGE // 512) * 512)
    pages = torch.full((L // R.PAGE,), int(table[0]), dtype=torch.int32)
    pages[:n] = loc
    pos = torch.arange(a, a + Tq)
    nl_ = CP.n_local(pos, rank, c).float()
    bmax = nl_.reshape(1, Tq, 1).expand(tq, Tq, 1).contiguous()
    return pages, torch.zeros(tq, Tq, 1), bmax, L


def merge_flat(parts, Tq):
    """parts: [(o_un [tq, Tq, D], neg_max [tq, 128, G], sum [tq, 128, G])] -> [tq, Tq, D] fp32 (row = g * 128 + p)."""
    import torch

    o = torch.stack([p[0].float() for p in parts])
    tq = o.shape[1]
    nm = torch.stack([p[1].float().permute(0, 2, 1).reshape(tq, -1)[:, :Tq] for p in parts])
    ss = torch.stack([p[2].float().permute(0, 2, 1).reshape(tq, -1)[:, :Tq] for p in parts])
    m = -nm
    M = m.max(0).values
    w = torch.exp(m - M) * (ss > 0)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    num = (w[..., None] * o).sum(0)
    den = (w * ss).sum(0)
    return num / den[..., None]
