"""Ergo ops in plain PyTorch (fp32 unless stated). docs/MODEL.md is the spec these implement."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """x * rsqrt(mean(x^2) + eps) [* weight], computed in fp32 (transformers' ErgoRMSNorm / F.rms_norm)."""
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * weight.float() if weight is not None else y


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def residual_gate(branch: torch.Tensor, residual: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """ErgoResidualGate: sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * residual.
    The two coefficients satisfy a^2 + b^2 = 1 (b = sqrt(1 - a^2)), a variance-preserving mix."""
    a, b = residual_gate_coefs(w)
    return a * branch + b * residual


def residual_gate_coefs(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.float()
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * F.softplus(w))
    return a, b


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved RoPE tables [T, head_dim] (fp32). Angles in fp64 (as transformers: fp32 angles lose phase at long
    positions): inv_freq_i = 1 / theta^(2i / D) (computed in fp32, as transformers), angle = pos * inv_freq,
    each frequency repeated twice (pairs (2i, 2i+1))."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = positions.double()[:, None] * inv_freq.double()[None, :]
    ang = torch.repeat_interleave(ang, 2, dim=-1)
    return ang.cos().float(), ang.sin().float()


def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)  (interleaved, NOT Llama's rotate_half)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, heads, D]; cos/sin [T, D]."""
    return x * cos[:, None, :] + rotate_pairs(x) * sin[:, None, :]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_pos: torch.Tensor, k_pos: torch.Tensor,
              window: int | None, scale: float, block: int = 2048) -> torch.Tensor:
    """Causal GQA attention, fp32. q [T, Hq, D], k/v [S, Hkv, D] (all keys visible so far, including the T new
    ones), positions absolute. Key j is visible to query i iff k_pos[j] <= q_pos[i] and (window is None or
    k_pos[j] > q_pos[i] - window), i.e. a local layer sees `window` keys including its own position.
    Query rows in blocks; each block touches only the key range it can see (window / causal bound) and runs
    torch's fused SDPA (fp32, online softmax) with an explicit boolean mask. Returns [T, Hq, D]."""
    T, Hq, D = q.shape
    out = torch.empty(T, Hq, D, dtype=torch.float32)
    kk = k.float().transpose(0, 1)[None]       # [1, Hkv, S, D]
    vv = v.float().transpose(0, 1)[None]
    for r0 in range(0, T, block):
        r1 = min(T, r0 + block)
        qp = q_pos[r0:r1]
        hi_pos = int(qp.max())
        s1 = int(torch.searchsorted(k_pos, torch.tensor(hi_pos), right=True))
        s0 = 0 if window is None else int(torch.searchsorted(k_pos, torch.tensor(int(qp.min()) - (window - 1))))
        kp = k_pos[s0:s1]
        mask = kp[None, :] <= qp[:, None]
        if window is not None:
            mask &= kp[None, :] > (qp[:, None] - window)
        qb = q[r0:r1].float().transpose(0, 1)[None]                      # [1, Hq, R, D]
        o = F.scaled_dot_product_attention(qb, kk[:, :, s0:s1], vv[:, :, s0:s1], attn_mask=mask[None, None],
                                           scale=scale, enable_gqa=True)
        out[r0:r1] = o[0].transpose(0, 1)
    return out


def attention_naive(q, k, v, q_pos, k_pos, window, scale):
    """Unblocked textbook version of ``attention`` (tests)."""
    Hq, Hkv = q.shape[1], k.shape[1]
    g = Hq // Hkv
    kk = k.float().repeat_interleave(g, dim=1)
    vv = v.float().repeat_interleave(g, dim=1)
    s = torch.einsum("thd,shd->hts", q.float(), kk) * scale
    m = k_pos[None, :] <= q_pos[:, None]
    if window is not None:
        m &= k_pos[None, :] > q_pos[:, None] - window
    s = s.masked_fill(~m[None], float("-inf"))
    return torch.einsum("hts,shd->thd", torch.softmax(s, -1), vv)


def router(x: torch.Tensor, gate_w: torch.Tensor, bias: torch.Tensor, top_k: int, scaling: float):
    """Sigmoid top-k routing with DeepSeek's aux-loss-free bias (selection only).
    gate_w [H, E] (x @ W). Returns (weights [T, k] fp32, ids [T, k] int64, scores [T, E])."""
    logits = x.float() @ gate_w.float()
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + bias.float(), top_k, dim=-1).indices      # sorted by biased score (order is irrelevant)
    w = scores.gather(1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * scaling
    return w, ids, scores


def topk_with_margin(logits: torch.Tensor, k: int = 8):
    """Per row: top-k ids and values, and top1 - top2 margin. logits [T, V] fp32."""
    v, i = torch.topk(logits.float(), k, dim=-1)
    return i, v, (v[:, 0] - v[:, 1])


def fmt_bytes(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def ceil_div(a, b):
    return -(-a // b)


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "math", "torch", "F")]
