"""Ergo decode attention block (one decode token per sequence) on nkilib `attention_block_tkg`, per attention-TP rank.

One kernel call per layer does: QKV projection (normed input x) -> per-head Q/K RMSNorm -> RoPE (local layers;
contiguous-halves form on the permuted basis, see attn_ref) -> attention over the paged cache (flash-decoding tiles,
in-kernel position mask) + the new token -> the new token's K/V written into its cache slot -> output projection
(partial sum over the attention TP group; the engine reduces it).

Cache / page-table conventions: docs/INTERFACES.md "Attention kernel API" and `attn_ref`.
- global layer: `pages` [B, S_ctx / PAGE] positional page table (-1 past the sequence), `pos` = position of the new
  token; S_ctx = the context bucket (multiple of 128 * 128 = 16384, so the kernel's 128-block folds tile it).
- local layer: `pages` = `local_table(ring, pos)`: the ring's pages in positional order from page index
  k0 = (p - 511) // 128, padded with -1 to LOCAL_S_CTX / PAGE entries; the kernel sees relative positions
  `p - 128 k0` and a window start `p - 511 - 128 k0`.

`decode_kernel_local` / `decode_kernel_global` are the plain kernel functions (the caller applies `nki.jit` and
launches them on the LNC2 grid); `decode_args` builds their tensor arguments from Ergo-level inputs.
"""

from __future__ import annotations

import numpy as np
import torch

from . import attn_ref as R

# The kernel tiles the positional window in folds of 128 blocks (block_len shrinks until S_ctx / block_len is a
# multiple of 128, or of 256 when the two cores split the context), so S_ctx must be a power-of-two multiple of 128
# pages' worth: the local window of 512 + 1 tokens therefore runs at S_ctx 1024 (8 page entries, the last 3 always -1).
LOCAL_S_CTX = 1024


def _block(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start, slots,
           W_out, max_ctx=None, skip_attention: bool = False, update_cache: bool = True,
           transposed_out: bool = False, transposed_in: bool = False):
    """nkilib attention_block_tkg with Ergo's settings. Shapes (per rank): X [B, 1, H] bf16; W_qkv [H, (tq+2)*D];
    q_norm/k_norm [1, D]; cos/sin [D/2, B, 1] or None; K_cache/V_cache [num_pages, PAGE, D]; pages [B, S_ctx/PAGE]
    int32; active_mask [1, B, tq, 1] uint8; pos_ids / swa_start [B, 1] fp32 (swa_start None for global);
    slots [B, 1] int32; W_out [tq*D, H]. Returns (out [B, H] bf16, K_cache, V_cache)."""
    from ._nkl import nkl

    QuantizationType = nkl("core.utils.common_types").QuantizationType
    attention_block_tkg = nkl("experimental.transformer.attention_block_tkg").attention_block_tkg

    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None,
        rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=R.EPS,
        rmsnorm_QK_pre_rope_W_Q=q_norm, rmsnorm_QK_pre_rope_W_K=k_norm,
        cos=cos, sin=sin, rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False, active_blocks_table=pages, K_cache=K_cache, V_cache=V_cache,
        attention_mask=active_mask, sink=None,
        update_cache=update_cache, kv_cache_update_idx=slots,
        W_out=W_out, bias_out=None, quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=transposed_out, transposed_in=transposed_in, out_in_sb=False, skip_attention=skip_attention,
        softmax_scale=R.SCALE, pos_ids=pos_ids, swa_start_pos_ids=swa_start, max_context_len=max_ctx,
    )


def decode_kernel_local(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                        swa_start, slots, W_out):
    """Local (sliding-window, RoPE) layer: kernel arguments = `decode_args(..., local=True)`."""
    return _block(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                  slots, W_out)


def decode_kernel_global(X, W_qkv, q_norm, k_norm, K_cache, V_cache, pages, active_mask, pos_ids, slots, W_out):
    """Global (NoPE, full context) layer: kernel arguments = `decode_args(..., local=False)`."""
    return _block(X, W_qkv, q_norm, k_norm, None, None, K_cache, V_cache, pages, active_mask, pos_ids, None,
                  slots, W_out)


def decode_kernel_noattn(X, W_qkv, q_norm, k_norm, K_cache, V_cache, pages, active_mask, pos_ids, slots, W_out):
    """Benchmark control: the global kernel with skip_attention (projections, norms, KV append, no attention)."""
    return _block(X, W_qkv, q_norm, k_norm, None, None, K_cache, V_cache, pages, active_mask, pos_ids, None,
                  slots, W_out, skip_attention=True)


def decode_kernel_local_noproj(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                               swa_start, slots):
    """Local layer without the output projection: returns (attn [B, tq, D, 1], K_cache, V_cache)."""
    return _block(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                  slots, None)


def decode_kernel_global_noproj(X, W_qkv, q_norm, k_norm, K_cache, V_cache, pages, active_mask, pos_ids, slots):
    """Global layer without the output projection: returns (attn [B, tq, D, 1], K_cache, V_cache)."""
    return _block(X, W_qkv, q_norm, k_norm, None, None, K_cache, V_cache, pages, active_mask, pos_ids, None, slots,
                  None)


def decode_qkv_kernel_global(X, W_qkv, q_norm, k_norm, K_cache, V_cache, pages, active_mask, pos_ids, slots):
    """Global layer, projections only (nkilib block with skip_attention, no cache update): returns (qT [D, B*tq]
    unscaled (QK-normed), k_new [D, B, 1], v_new [B, 1, 1, D]). Front half of attn_decode_long.global_decode_layer_v3."""
    return _block(X, W_qkv, q_norm, k_norm, None, None, K_cache, V_cache, pages, active_mask, pos_ids, None, slots,
                  None, skip_attention=True, update_cache=False)


def decode_kernel_local_tout(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                             swa_start, slots, W_out):
    """Local layer with transposed_out (o-proj output [128, lnc, H/lnc/128, B]); benchmark variant."""
    return _block(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                  slots, W_out, transposed_out=True)


def decode_kernel_local_tio(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                            swa_start, slots, W_out):
    """Local layer with transposed_in (X [128, lnc, H/lnc/128, B]) and transposed_out; benchmark variant."""
    return _block(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                  slots, W_out, transposed_out=True, transposed_in=True)


def kernel_for(local: bool):
    return decode_kernel_local if local else decode_kernel_global


def local_table(ring: torch.Tensor, pos: torch.Tensor):
    """ring [B, RING] page ids, pos [B] -> (pages [B, LOCAL_S_CTX/PAGE] int32, k0 [B])."""
    B = ring.shape[0]
    n = LOCAL_S_CTX // R.PAGE
    pages = torch.full((B, n), -1, dtype=torch.int32)
    k0 = torch.clamp(pos - (R.WINDOW - 1), min=0) // R.PAGE
    for b in range(B):
        for i in range(R.RING):
            if R.PAGE * (int(k0[b]) + i) <= int(pos[b]):
                pages[b, i] = ring[b, (int(k0[b]) + i) % R.RING]
    return pages, k0


def decode_args(x: torch.Tensor, W: R.RankWeights, K_pool, V_pool, table: torch.Tensor, pos: torch.Tensor,
                local: bool, s_ctx: int | None = None) -> dict:
    """Ergo-level inputs -> kernel arguments (torch tensors). x [B, H] bf16 (normed); table: global [B, n] positional
    pages, local [B, RING] ring; pos [B] int; s_ctx: global context bucket (default: the table width * PAGE)."""
    B = x.shape[0]
    pos = pos.long()
    if local:
        pages, k0 = local_table(table, pos)
        rel = pos - R.PAGE * k0
        start = torch.clamp(pos - (R.WINDOW - 1), min=0) - R.PAGE * k0
        c, s = R.rope_cos_sin(pos)
        cos = c.t().reshape(R.HALF, B, 1).to(torch.bfloat16)
        sin = s.t().reshape(R.HALF, B, 1).to(torch.bfloat16)
        swa = start.float().reshape(B, 1)
    else:
        n = (s_ctx or table.shape[1] * R.PAGE) // R.PAGE
        pages = torch.full((B, n), -1, dtype=torch.int32)
        pages[:, : min(n, table.shape[1])] = table[:, :n].int()
        rel, cos, sin, swa = pos, None, None, None
    slots = torch.stack([R.slots_of(table[b], pos[b:b + 1], local) for b in range(B)]).to(torch.int64)
    args = dict(
        X=x.reshape(B, 1, R.H).to(torch.bfloat16),
        W_qkv=W.W_qkv, q_norm=W.q_norm.reshape(1, R.D).to(torch.bfloat16),
        k_norm=W.k_norm.reshape(1, R.D).to(torch.bfloat16),
        cos=cos, sin=sin, K_cache=K_pool, V_cache=V_pool, pages=pages,
        active_mask=torch.ones(1, B, W.tq, 1, dtype=torch.uint8),
        pos_ids=rel.float().reshape(B, 1), swa_start=swa, slots=slots.to(torch.int32), W_out=W.W_out,
    )
    if not local:  # the global kernel takes no RoPE / window arguments
        del args["cos"], args["sin"], args["swa_start"]
    return args


def to_numpy(args: dict) -> dict:
    """torch kernel args -> numpy (bf16 via ml_dtypes) for nki.simulate."""
    import ml_dtypes

    out = {}
    for k, v in args.items():
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.bfloat16:
                out[k] = v.float().numpy().astype(ml_dtypes.bfloat16)
            elif v.dtype == torch.float8_e4m3fn:  # Trainium E4M3 bytes (|x| <= 240: same bits)
                out[k] = v.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)
            elif k == "slots":
                out[k] = v.numpy().astype(np.uint32)
            else:
                out[k] = v.numpy()
        else:
            out[k] = v
    return out
