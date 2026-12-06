"""FP8 (E4M3) KV for the global layers (engine2; INTERFACES "FP8 global KV", agreed with attn): one fp32 scale per
token and KV head, written with the token, so decode can append token by token and a page never needs re-quantizing.

    s  = max(amax|x| over head_dim / 240, 2^-60)
    x8 = clamp(x / s, -240, 240).to(float8_e4m3fn)        (240: Trainium's IEEE-style E4M3 max; the bytes then mean
    x  = x8.float() * s                                    the same on CPU and device)
"""
from __future__ import annotations

import os

import torch

E4M3_MAX = 240.0
FP8 = torch.float8_e4m3fn
# ERGO_KV8_BF16IN=1 (dspark / lead, default off until gated): quantize from the bf16-rounded K / V (what the BF16 pools
# store). The fp32 per-token scale then no longer carries last-ulp noise of the row's matmul shape (a verify block's 4
# rows vs 1, other neighbours): FP8 writes as batch-invariant as BF16's (CPU: 101-112 committed scales differed at
# <= 7e-7 between batched verify and plain decoding, 0 with this; j483's late FP8 flips). Accuracy: bf16 (8-bit mantissa)
# before E4M3 (3-bit).
BF16IN = os.environ.get("ERGO_KV8_BF16IN", "0") == "1"


def quantize(x: torch.Tensor):
    """x [..., D] -> (x8 [..., D] float8_e4m3fn, s [...] fp32)."""
    xf = x.to(torch.bfloat16).float() if BF16IN else x.float()
    s = torch.clamp(xf.abs().amax(-1) / E4M3_MAX, min=2.0 ** -60)
    x8 = torch.clamp(xf / s[..., None], -E4M3_MAX, E4M3_MAX).to(FP8)
    return x8, s


def dequant(x8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x8.float() * s[..., None].float()


def roundtrip(x: torch.Tensor) -> torch.Tensor:
    """What a KV value reads back as after an FP8 write (the reference's FP8-KV semantics)."""
    return dequant(*quantize(x))
