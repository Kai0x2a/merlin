"""Pure-tensor Cosmos3 MoT math shared by the CPU reference and the Neuron TP engine.

Every function takes plain tensors (no modules), so the same code runs eagerly on CPU, inside
``torch.compile`` regions on a NeuronCore, and with tensor-parallel weight shards: per-rank head and
FFN counts come from the weight shapes, and ``ar`` (sum over TP ranks, identity when ``None``) is the
only collective. Weights are stored transposed (``[in, out]``) so every projection is ``x @ w``.

Numerics follow ``diffusers.Cosmos3OmniTransformer`` in BF16: RMSNorm in FP32 rounded to the weight
dtype before the scale, mRoPE in FP32 rounded to BF16, attention scores and softmax in FP32.

One layer has two pathways that share only attention:
  und (understanding / autoregressive text): causal self-attention over und tokens.
  gen (generation / diffusion tokens): full attention over [und keys ; gen keys].
The und pathway never reads gen tokens, so for a diffusion request its per-layer K/V are a function of
the prompt alone: computed once and reused by every denoising step (and every CFG pass of that prompt).
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch

F32 = torch.float32
BF16 = torch.bfloat16

AllReduce = Callable[[torch.Tensor], torch.Tensor] | None


class PathW(NamedTuple):
    """One pathway (und or gen) of one decoder layer; projections transposed to [in, out]."""

    ln1: torch.Tensor  # [H]
    wq: torch.Tensor  # [H, nq*hd]
    wk: torch.Tensor  # [H, nkv*hd]
    wv: torch.Tensor  # [H, nkv*hd]
    qn: torch.Tensor  # [hd]
    kn: torch.Tensor  # [hd]
    wo: torch.Tensor  # [nq*hd, H]
    ln2: torch.Tensor  # [H]
    wg: torch.Tensor  # [H, I]
    wu: torch.Tensor  # [H, I]
    wd: torch.Tensor  # [I, H]


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """diffusers ``RMSNorm``: FP32 variance, normalize, round to the weight dtype, scale."""
    var = x.to(F32).pow(2).mean(-1, keepdim=True)
    h = x * torch.rsqrt(var + eps)
    return h.to(w.dtype) * w


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [N, h, hd]; cos/sin [N, hd]."""
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


def rope_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=F32) / head_dim))


def mrope_cos_sin(position_ids: torch.Tensor, head_dim: int, theta: float, axes: tuple[int, int, int],
                  dtype=BF16) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved unified-3D mRoPE (``Cosmos3VLTextRotaryEmbedding``).

    position_ids: [3, N] (t, h, w; float for fps-modulated video) or [N] (text: all axes equal).
    Returns cos, sin [N, head_dim] in ``dtype``. Frequency slot i uses axis t, except slots
    1, 4, 7, ... < 3*axes[1] use h and slots 2, 5, 8, ... < 3*axes[2] use w.
    """
    if position_ids.ndim == 1:
        position_ids = position_ids[None].expand(3, -1)
    inv = rope_inv_freq(head_dim, theta).to(position_ids.device)
    freqs = position_ids.to(F32)[:, :, None] * inv[None, None, :]  # [3, N, hd/2]
    f = freqs[0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        idx = slice(offset, axes[dim] * 3, 3)
        f[..., idx] = freqs[dim, ..., idx]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def project_qkv(x: torch.Tensor, w: PathW, cos: torch.Tensor, sin: torch.Tensor, head_dim: int, eps: float):
    """Pre-norm, Q/K/V projection, per-head QK RMSNorm, RoPE. Returns q [N,nq,hd], k [N,nkv,hd], v [N,nkv,hd]."""
    n = x.shape[0]
    h = rmsnorm(x, w.ln1, eps)
    q = (h @ w.wq).view(n, -1, head_dim)
    k = (h @ w.wk).view(n, -1, head_dim)
    v = (h @ w.wv).view(n, -1, head_dim)
    q = apply_rope(rmsnorm(q, w.qn, eps), cos, sin)
    k = apply_rope(rmsnorm(k, w.kn, eps), cos, sin)
    return q, k, v


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
           q_chunk: int | None = None) -> torch.Tensor:
    """GQA attention. q [N, nq, hd], k/v [M, nkv, hd], mask bool broadcastable to [N, M] (True = keep).

    Scores and softmax in FP32, probabilities rounded to v's dtype for PV. Returns [N, nq*hd].
    ``q_chunk``: process queries in static chunks (bounds the [heads, chunk, M] score tensor on device).
    """
    n = q.shape[0]
    if q_chunk is not None and n > q_chunk:
        outs = []  # static chunks; the last one may be shorter
        for a in range(0, n, q_chunk):
            mk = None if mask is None else (mask if mask.shape[0] == 1 else mask[a:a + q_chunk])
            outs.append(attend(q[a:a + q_chunk], k, v, mk))
        return torch.cat(outs, 0)
    n, nq, hd = q.shape
    m, nkv, _ = k.shape
    g = nq // nkv
    qh = q.permute(1, 0, 2).reshape(nkv, g * n, hd)  # head h = kv*g + j
    kh = k.permute(1, 2, 0)  # [nkv, hd, M]
    s = (qh @ kh).to(F32) * (hd**-0.5)  # [nkv, g*N, M]
    if mask is not None:
        s = s.view(nkv, g, n, m).masked_fill(~mask, float("-inf")).view(nkv, g * n, m)
    p = torch.softmax(s, dim=-1).to(v.dtype)
    o = p @ v.permute(1, 0, 2)  # [nkv, g*N, hd]
    return o.view(nq, n, hd).permute(1, 0, 2).reshape(n, nq * hd)


def _ar(t: torch.Tensor, ar: AllReduce) -> torch.Tensor:
    return t if ar is None else ar(t)


def mlp(x: torch.Tensor, w: PathW) -> torch.Tensor:
    return (torch.nn.functional.silu(x @ w.wg) * (x @ w.wu)) @ w.wd


def finish_layer(x: torch.Tensor, attn: torch.Tensor, w: PathW, eps: float, ar: AllReduce) -> torch.Tensor:
    """x + o_proj(attn) (row-parallel, summed by ar), then x + MLP(post-norm x)."""
    x = x + _ar(attn @ w.wo, ar)
    return x + _ar(mlp(rmsnorm(x, w.ln2, eps), w), ar)


def causal_mask(n: int, past: int, device=None) -> torch.Tensor:
    """[n, past + n]: query i (absolute past + i) sees keys j <= past + i."""
    qi = torch.arange(n, device=device)[:, None] + past
    kj = torch.arange(past + n, device=device)[None, :]
    return kj <= qi


def und_layer(x: torch.Tensor, w: PathW, cos: torch.Tensor, sin: torch.Tensor, head_dim: int, eps: float,
              past_k: torch.Tensor | None = None, past_v: torch.Tensor | None = None,
              mask: torch.Tensor | None = None, ar: AllReduce = None):
    """Causal und pathway over N new tokens after ``past`` cached ones.

    Returns (x_out, k, v): this call's new K (after norm + RoPE) and V, [N, nkv, hd] each, which are also
    exactly the und keys/values the gen pathway attends to.
    """
    q, k, v = project_qkv(x, w, cos, sin, head_dim, eps)
    kk = k if past_k is None else torch.cat([past_k, k], 0)
    vv = v if past_v is None else torch.cat([past_v, v], 0)
    if mask is None:
        mask = causal_mask(x.shape[0], kk.shape[0] - x.shape[0], x.device)
    o = attend(q, kk, vv, mask)
    return finish_layer(x, o, w, eps, ar), k, v


def gen_layer(x: torch.Tensor, w: PathW, cos: torch.Tensor, sin: torch.Tensor, head_dim: int, eps: float,
              und_k: torch.Tensor, und_v: torch.Tensor, key_mask: torch.Tensor | None = None,
              ar: AllReduce = None, q_chunk: int | None = None) -> torch.Tensor:
    """Full-attention gen pathway: gen queries over [und_k ; gen_k]. key_mask [U + N] (True = real key)."""
    q, k, v = project_qkv(x, w, cos, sin, head_dim, eps)
    kk = torch.cat([und_k, k], 0)
    vv = torch.cat([und_v, v], 0)
    o = attend(q, kk, vv, None if key_mask is None else key_mask[None, :], q_chunk)
    return finish_layer(x, o, w, eps, ar)


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    """diffusers ``Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)``: [N] -> [N, dim] FP32."""
    import math

    half = dim // 2
    ex = torch.exp(-math.log(max_period) * torch.arange(half, dtype=F32, device=t.device) / half)
    e = t[:, None].to(F32) * ex[None, :]
    return torch.cat([torch.cos(e), torch.sin(e)], dim=-1)
