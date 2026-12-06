"""Ergo chunked-prefill attention over the paged KV cache, per attention-TP rank.

Pipeline for one chunk of one sequence (positions [s, s + T)), per layer:
  1. `prefill_qkv` (torch, inside the layer's compiled region): QKV projection, per-head Q/K RMSNorm, RoPE (local
     layers, contiguous-halves form on the permuted basis) -> q [tq, T, D], k / v [T, D] bf16.
  2. `kv_write_kernel` (NKI): scatter the chunk's K/V rows into their cache slots (128 tokens per indirect DMA, the
     nkilib block-cache update form).
  3. `prefill_attn_kernel` (NKI, nkilib `attention_segmented_cte`): causal attention of the chunk's queries over the
     prefix pages + the chunk's own pages (online-softmax over prefix segments; sliding window 512 on local layers).
  4. `o_proj` (torch): [T, tq * D] @ W_out -> partial [T, H] (the engine reduces over the attention TP group).

Page alignment: the kernel needs the prefix length to be a multiple of PAGE and the query length a multiple of 128.
A chunk starting mid-page (s % PAGE != 0) runs its queries from a = PAGE * (s // PAGE): the first s - a query rows
are padding (their outputs are discarded; the keys a..s-1 are already in the page); the query length is rounded up
to a multiple of 128 with trailing padding rows (their keys are masked causally and their outputs discarded; their
K/V slots are not written).

Local layers see a positional table that starts at page index k0 = max(0, a / PAGE - 4) (the 4 prefix pages the
window can reach) followed by the chunk's pages; global layers see the sequence's full positional table.
"""

from __future__ import annotations

import torch

from . import attn_ref as R

PRIOR_SEG = 2048  # prefix tokens per online-softmax segment (compile-time; multiple of PAGE)


# ----------------------------------------------------------------------------------------------- NKI kernels


def prefill_attn_kernel(q, k_cache, v_cache, block_tables, prior_tokens, tq: int, local: bool,
                        prior_seg: int = PRIOR_SEG):
    """q [tq, Tq, D] bf16 (Tq multiple of 128, unscaled); k_cache/v_cache [num_pages, 1, PAGE, D] (views of the
    [num_pages, PAGE, D] pools); block_tables [1, n] int32 positional pages from the table's first page;
    prior_tokens [1, 1] int32 (multiple of PAGE) = query row 0's offset from the table's first slot.
    Returns out [tq, Tq, D] bf16."""
    from ._nkl import nkl

    attention_segmented_cte = nkl("core.attention.attention_segmented_cte").attention_segmented_cte

    return attention_segmented_cte(q, k_cache, v_cache, block_tables, prior_tokens, block_size=R.PAGE,
                                   prior_seg_size=prior_seg, scale=R.SCALE, tp_q=True, tp_out=False,
                                   sliding_window=(R.WINDOW if local else None), num_q_heads=tq)


def kv_write_kernel(k, v, K_cache, V_cache, slots):
    """Scatter k / v [T, D] bf16 (T multiple of 128) into the pools K_cache / V_cache [num_pages, PAGE, D] at
    slots [T, 1] int32 (page * PAGE + offset; -1 = skip). 128-token tiles alternate between the LNC2 programs. Returns the
    pools (written in place)."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    T, D = k.shape
    P, L, _ = K_cache.shape
    tile = nl.tile_size.pmax
    _, n_prgs, prg = get_verified_program_sharding_info("kv_write", (0, 1), 2)
    Kf = K_cache.reshape((P * L, D))
    Vf = V_cache.reshape((P * L, D))
    for i in range(prg, T // tile, n_prgs):  # 128-token tiles round-robin over the programs
        t0 = i * tile
        idx = nl.ndarray((tile, 1), dtype=slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(idx, slots[nl.ds(t0, tile)])
        for src, dst in ((k, Kf), (v, Vf)):
            rows = nl.ndarray((tile, D), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(rows, src[nl.ds(t0, tile), :])
            nisa.dma_copy(dst=dst.ap(pattern=[[D, tile], [1, D]], offset=0, vector_offset=idx, indirect_dim=0),
                          src=rows, oob_mode=oob_mode.skip)
    return K_cache, V_cache


# ----------------------------------------------------------------------------------------------- torch pieces


def prefill_qkv(x: torch.Tensor, W: R.RankWeights, pos: torch.Tensor, local: bool):
    """x [T, H] bf16 (normed input), pos [T] int -> q [tq, T, D], k [T, D], v [T, D] bf16 (device-friendly ops)."""
    T = x.shape[0]
    y = (x @ W.W_qkv.to(x.dtype)).view(T, W.tq + 2, R.D)
    q, k, v = y[:, :W.tq], y[:, W.tq], y[:, W.tq + 1]

    def norm(t, w):
        tf = t.float()
        return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + R.EPS) * w.to(tf.device).float()

    q, k = norm(q, W.q_norm), norm(k, W.k_norm)
    if local:
        c, s = R.rope_cos_sin(pos.cpu())
        c, s = c.to(x.device), s.to(x.device)
        q, k = R.rope_contig(q, c[:, None], s[:, None]), R.rope_contig(k, c, s)
    return q.to(torch.bfloat16).transpose(0, 1).contiguous(), k.to(torch.bfloat16), v.to(torch.bfloat16)


def o_proj(o: torch.Tensor, W: R.RankWeights) -> torch.Tensor:
    """o [tq, T, D] -> partial [T, H] fp32."""
    T = o.shape[1]
    return (o.transpose(0, 1).reshape(T, W.tq * R.D) @ W.W_out.to(o.dtype)).float()


# ----------------------------------------------------------------------------------------------- argument builders


def chunk_geometry(s: int, T: int):
    """-> (a, lead, Tq): query row 0 is position a = PAGE * (s // PAGE); rows [lead, lead + T) are the chunk;
    Tq = lead + T rounded up to 128."""
    a = (s // R.PAGE) * R.PAGE
    lead = s - a
    Tq = -(-(lead + T) // 128) * 128
    return a, lead, Tq


def prefill_args(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, table: torch.Tensor, s: int, local: bool):
    """Chunk tensors (q [tq, T, D], k/v [T, D]) of a chunk at positions [s, s + T) and the sequence's positional page
    table `table` [n] (global: all pages from position 0; local: pages for page indices 0.. as far as the
    host keeps them; only indices >= max(0, s // PAGE - 4) are read) -> (attn kwargs, write kwargs, lead).
    The table must cover positions up to a + Tq."""
    tq, T, D = q.shape
    a, lead, Tq = chunk_geometry(s, T)
    qp = torch.zeros(tq, Tq, D, dtype=q.dtype, device=q.device)
    qp[:, lead:lead + T] = q
    k0 = max(0, a // R.PAGE - 4) if local else 0
    n_pages = -(-(a + Tq) // R.PAGE)
    bt = table[k0:n_pages].reshape(1, -1).to(torch.int32)
    prior = torch.tensor([[a - R.PAGE * k0]], dtype=torch.int32)
    kp = torch.zeros(Tq, D, dtype=k.dtype, device=k.device)
    vp = torch.zeros_like(kp)
    kp[lead:lead + T], vp[lead:lead + T] = k, v
    pos = torch.arange(a, a + Tq)
    slots = table[(pos // R.PAGE).clamp(max=table.shape[0] - 1)].long() * R.PAGE + pos % R.PAGE
    valid = (pos >= s) & (pos < s + T)
    slots = torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32).reshape(Tq, 1)
    attn = dict(q=qp, block_tables=bt, prior_tokens=prior)
    write = dict(k=kp, v=vp, slots=slots)
    return attn, write, lead
