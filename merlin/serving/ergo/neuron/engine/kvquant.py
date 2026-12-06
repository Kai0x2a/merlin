"""FP8 (E4M3) KV quantization for global layers: one fp32 scale per token and KV head.

    s  = max(amax(|x|) over head_dim / 240, 2^-60)
    x8 = clamp(x / s, -240, 240).to(float8_e4m3fn)
    x  = x8.float() * s
"""

from __future__ import annotations

import torch

E4M3_MAX = 240.0
FP8 = torch.float8_e4m3fn


def quantize(x: torch.Tensor):
    """x [..., D] -> (x8 [..., D] float8_e4m3fn, s [...] fp32)."""
    xf = x.float()
    s = torch.clamp(xf.abs().amax(-1) / E4M3_MAX, min=2.0**-60)
    x8 = torch.clamp(xf / s[..., None], -E4M3_MAX, E4M3_MAX).to(FP8)
    return x8, s


def dequant(x8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x8.float() * s[..., None].float()


def roundtrip(x: torch.Tensor) -> torch.Tensor:
    return dequant(*quantize(x))
