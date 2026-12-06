"""CPU PyTorch reference of Ergo attention, per attention-TP rank, over the paged KV layout of docs/INTERFACES.md
"Attention kernel API". Every NKI attention kernel in `ergo/neuron/ops/attn_*.py` is tested against this module, and
this module is tested against the unsharded transformers-`modeling_ergo` semantics (`full_attention_hf`).

Model facts (transformers `modeling_ergo`): global layers are `(layer + 1) % 4 == 0` (NoPE, full causal context);
local layers use interleaved RoPE (theta 1e6, full head_dim) and a 512-token causal window that includes the current
token; per-head RMSNorm on Q and K (fp32 weight, eps 1e-12) before RoPE; softmax scale 1/sqrt(128).

Kernel-side conventions implemented here:
- `ROPE_PERM` is applied to the 128 rows of every Q and K head (and to q_norm / k_norm) at load time, turning the
  interleaved RoPE pairs (2i, 2i+1) into contiguous halves (i, 64 + i). Q.K is unchanged, so the cache holds K in the
  permuted basis.
- A KV pool is `[num_pages, PAGE, 128]` per layer and rank; a page table row lists the page of every page index
  (positions [PAGE j, PAGE (j+1))), -1 past the sequence. Local layers keep a ring of `RING` pages: page index j lives
  in ring entry j % RING.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

H = 8192
NQ = 64
NKV = 8
D = 128
HALF = D // 2
THETA = 1.0e6
WINDOW = 512
EPS = 1e-12
SCALE = 1.0 / math.sqrt(D)
PAGE = 128
RING = 5  # local-layer ring pages per sequence (640 slots >= WINDOW + PAGE)
N_LAYERS = 64

ROPE_PERM = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])


def is_global(layer: int) -> bool:
    return (layer + 1) % 4 == 0


GLOBAL_LAYERS = [i for i in range(N_LAYERS) if is_global(i)]
LOCAL_LAYERS = [i for i in range(N_LAYERS) if not is_global(i)]


# ----------------------------------------------------------------------------------------------- weights


@dataclass
class RankWeights:
    """One attention-TP rank's weights in kernel layout (see module docstring)."""

    W_qkv: torch.Tensor  # [H, (tq + 2) * D] bf16: Q heads (permuted), K (permuted), V
    W_out: torch.Tensor  # [tq * D, H] bf16
    q_norm: torch.Tensor  # [D] fp32 (permuted)
    k_norm: torch.Tensor  # [D] fp32 (permuted)
    tq: int
    kv_head: int


def shard_weights(wqkv: torch.Tensor, wo: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor, tp: int,
                  rank: int) -> RankWeights:
    """Checkpoint tensors (`attention.wqkv.weight` [10240, 8192], `attention.wo.weight` [8192, 8192], q/k_norm [128])
    -> rank `rank` of attention TP `tp` (8 | 16 | 32 | 64)."""
    assert tp in (8, 16, 32, 64) or tp in (1, 2, 4), tp
    tq = NQ // tp
    g = rank * NKV // tp if tp >= NKV else None
    assert g is not None, "tp < 8 (several KV heads per rank) is not a supported layout"
    heads = range(rank * tq, (rank + 1) * tq)
    rows = [wqkv[h * D:(h + 1) * D][ROPE_PERM] for h in heads]
    rows.append(wqkv[NQ * D + g * D: NQ * D + (g + 1) * D][ROPE_PERM])
    rows.append(wqkv[(NQ + NKV) * D + g * D: (NQ + NKV) * D + (g + 1) * D])
    W_qkv = torch.cat(rows, 0).t().contiguous().to(torch.bfloat16)
    W_out = wo[:, rank * tq * D:(rank + 1) * tq * D].t().contiguous().to(torch.bfloat16)
    return RankWeights(W_qkv, W_out, q_norm.float()[ROPE_PERM].contiguous(), k_norm.float()[ROPE_PERM].contiguous(),
                       tq, g)


def random_layer_weights(seed: int = 0, dtype=torch.bfloat16):
    """Synthetic checkpoint-layout tensors with realistic scales (fan-in init; norms near 1)."""
    g = torch.Generator().manual_seed(seed)
    wqkv = (torch.randn(NQ * D + 2 * NKV * D, H, generator=g) / math.sqrt(H)).to(dtype)
    wo = (torch.randn(H, NQ * D, generator=g) / math.sqrt(NQ * D)).to(dtype)
    q_norm = 1.0 + 0.1 * torch.randn(D, generator=g)
    k_norm = 1.0 + 0.1 * torch.randn(D, generator=g)
    return wqkv, wo, q_norm, k_norm


# ----------------------------------------------------------------------------------------------- RoPE / norms


def rope_cos_sin(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pos [...] int -> cos, sin [..., HALF] fp32 (angles in float64, as the reference)."""
    inv = 1.0 / (THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    ang = pos.to(torch.float64)[..., None] * inv
    return ang.cos().float(), ang.sin().float()


def rope_contig(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Contiguous-halves RoPE on the permuted basis: pair i = (x[i], x[64 + i]). x [..., D]; cos/sin broadcast
    to [..., HALF]."""
    x1, x2 = x[..., :HALF], x[..., HALF:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF `apply_rotary_pos_emb` with `rotate_half` = stack([-x[1::2], x[::2]]) (unpermuted basis)."""
    c = torch.repeat_interleave(cos, 2, -1)
    s = torch.repeat_interleave(sin, 2, -1)
    rot = torch.stack([-x[..., 1::2], x[..., ::2]], -1).flatten(-2)
    return x * c + rot * s


def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


# ----------------------------------------------------------------------------------------------- per-rank pieces


def qkv(x: torch.Tensor, W: RankWeights, pos: torch.Tensor, local: bool):
    """x [N, H] (normed input), pos [N] -> q [N, tq, D], k [N, D], v [N, D] fp32 (q not scaled)."""
    y = (x.float() @ W.W_qkv.float()).view(x.shape[0], W.tq + 2, D)
    q, k, v = y[:, :W.tq], y[:, W.tq], y[:, W.tq + 1]
    q, k = rms(q, W.q_norm), rms(k, W.k_norm)
    if local:
        c, s = rope_cos_sin(pos)
        q, k = rope_contig(q, c[:, None], s[:, None]), rope_contig(k, c, s)
    return q, k, v


def attend(q: torch.Tensor, q_pos: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_pos: torch.Tensor,
           local: bool) -> torch.Tensor:
    """q [Nq, tq, D], keys k/v [L, D] at positions k_pos [L] (-1 = invalid) -> out [Nq, tq, D] fp32."""
    s = torch.einsum("nhd,ld->nhl", q.float(), k.float()) * SCALE
    diff = q_pos[:, None] - k_pos[None, :]
    ok = (k_pos[None, :] >= 0) & (diff >= 0)
    if local:
        ok &= diff < WINDOW
    s = s.masked_fill(~ok[:, None, :], float("-inf"))
    return torch.einsum("nhl,ld->nhd", torch.softmax(s, -1), v.float())


def slots_of(pages: torch.Tensor, pos: torch.Tensor, ring: bool) -> torch.Tensor:
    """Physical slot (page * PAGE + offset) of each position; pages [n] one sequence's table (positional for global,
    the ring for local)."""
    j = pos // PAGE
    if ring:
        j = j % RING
    return pages[j].long() * PAGE + pos % PAGE


def write_kv(K_pool, V_pool, slots, k, v):
    K_pool.view(-1, D)[slots] = k.to(K_pool.dtype)
    V_pool.view(-1, D)[slots] = v.to(V_pool.dtype)


def read_kv(K_pool, V_pool, slots):
    return K_pool.view(-1, D)[slots], V_pool.view(-1, D)[slots]


def ring_window_pages(ring_pages: torch.Tensor, p: int) -> torch.Tensor:
    """Local decode at position p: the RING ring pages in positional order starting at page index k0 (so slot i of
    the returned table holds position PAGE * k0 + i). Returns (pages [RING], k0)."""
    k0 = max(0, (p - (WINDOW - 1)) // PAGE)
    return torch.stack([ring_pages[(k0 + i) % RING] for i in range(RING)]), k0


def decode_step(x, W: RankWeights, K_pool, V_pool, pages, pos, local: bool):
    """One decode step for a batch (in place on the pools). x [B, H] bf16, pages [B, n] (global: positional table;
    local: the ring [B, RING]), pos [B] int (position of the new token). Returns the o-proj partial [B, H] fp32."""
    q, k, v = qkv(x, W, pos, local)
    outs = []
    for b in range(x.shape[0]):
        p = int(pos[b])
        write_kv(K_pool, V_pool, slots_of(pages[b], pos[b:b + 1], local), k[b:b + 1], v[b:b + 1])
        lo = max(0, p - WINDOW + 1) if local else 0
        kp = torch.arange(lo, p + 1)
        kk, vv = read_kv(K_pool, V_pool, slots_of(pages[b], kp, local))
        outs.append(attend(q[b:b + 1], pos[b:b + 1], kk, vv, kp, local))
    o = torch.cat(outs).reshape(x.shape[0], W.tq * D)
    return o @ W.W_out.float()


def prefill_chunk(x, W: RankWeights, K_pool, V_pool, pages, start: int, local: bool):
    """One chunk of one sequence: x [T, H] at positions [start, start + T); pages = the sequence's positional table
    (global) or ring (local; only valid when the chunk's last RING pages suffice, i.e. a reference of the result, not
    of the scratch-page bookkeeping). Writes K/V, returns the o-proj partial [T, H] fp32."""
    T = x.shape[0]
    pos = torch.arange(start, start + T)
    q, k, v = qkv(x, W, pos, local)
    lo = max(0, start - WINDOW + 1) if local else 0
    kp_prior = torch.arange(lo, start)
    kk_p, vv_p = read_kv(K_pool, V_pool, slots_of(pages, kp_prior, local))
    kk = torch.cat([kk_p.float(), k.to(K_pool.dtype).float()])
    vv = torch.cat([vv_p.float(), v.to(V_pool.dtype).float()])
    o = attend(q, pos, kk, vv, torch.cat([kp_prior, pos]), local)
    write_kv(K_pool, V_pool, slots_of(pages, pos, local), k, v)
    return o.reshape(T, W.tq * D) @ W.W_out.float()


# ----------------------------------------------------------------------------------------------- unsharded HF form


def full_attention_hf(x, wqkv, wo, q_norm, k_norm, pos, local: bool, k_prior=None, v_prior=None, prior_pos=None):
    """Unsharded transformers-`modeling_ergo` attention (unpermuted weights, interleaved RoPE) for tokens x [N, H] at
    positions pos [N], attending to themselves (causally) and optional prior keys/values [L, NKV, D] (already normed /
    roped, unpermuted basis) at prior_pos [L]. Returns ([N, H] fp32 output, k [N, NKV, D], v [N, NKV, D])."""
    N = x.shape[0]
    y = (x.float() @ wqkv.float().t()).view(N, NQ + 2 * NKV, D)
    q, k, v = y[:, :NQ], y[:, NQ:NQ + NKV], y[:, NQ + NKV:]
    q, k = rms(q, q_norm), rms(k, k_norm)
    if local:
        c, s = rope_cos_sin(pos)
        q, k = rope_interleaved(q, c[:, None], s[:, None]), rope_interleaved(k, c[:, None], s[:, None])
    if k_prior is not None:
        K, V, P = torch.cat([k_prior.float(), k]), torch.cat([v_prior.float(), v]), torch.cat([prior_pos, pos])
    else:
        K, V, P = k, v, pos
    outs = []
    for h in range(NQ):
        g = h // (NQ // NKV)
        outs.append(attend(q[:, h:h + 1], pos, K[:, g], V[:, g], P, local))
    o = torch.cat(outs, 1).reshape(N, NQ * D)
    return o @ wo.float().t(), k, v


# ----------------------------------------------------------------------------------------------- FP8 global KV
# docs/INTERFACES.md "FP8 global KV": per-token row scale s = max(amax|x| / 240, 2^-60), x8 = clamp(x / s, +-240) as
# float8_e4m3fn (240 = Trainium's IEEE-style E4M3 max: the bytes mean the same on CPU and device).
FP8_MAX = 240.0


def kv_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., D] -> (x8 float8_e4m3fn [..., D], s fp32 [...]) per token row."""
    xf = x.float()
    s = (xf.abs().amax(-1) / FP8_MAX).clamp(min=2.0 ** -60)
    return (xf / s[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), s


def kv_dequant(x8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x8.float() * s[..., None]
