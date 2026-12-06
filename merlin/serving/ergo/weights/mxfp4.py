"""MXFP4 (OCP MX, E2M1 + E8M0, block 32) decoding and exact/near-exact re-encoding to FP8 E4M3 with power-of-two scales.

Checkpoint format (Amazon-FMR/Ergo rev 746d756, verified against Ergo-bf16, see docs/INTERFACES.md "Weights format"):
  blocks  U8 [E, N, K/2]   two E2M1 codes per byte, LOW nibble = even k (k = 2j), HIGH nibble = k = 2j+1
  scales  U8 [E, N, K/32]  E8M0 biased exponent: block multiplier 2^(s - 127) (255 = NaN; never present in Ergo)
  value[e, n, k] = E2M1[code(e, n, k)] * 2^(scales[e, n, k // 32] - 127)
with N = output features, K = input (contracted) features.

FP8 target: E4M3 bytes stored as torch.float8_e4m3fn but restricted to |w| <= 2^shift * 6 (default shift 5 -> 192) so
the bits mean the same in Trainium's IEEE-style e4m3 (max 240, exponent 15 = inf/nan) and in e4m3fn. Each group of
32-blocks shares one power-of-two scale 2^(g - 127 - shift) with g = the largest exponent of the group's non-zero
blocks; a block with exponent e then holds E2M1 * 2^(shift - (g - e)). E2M1 values have <= 2 significant bits, so
this is exact while d = g - e <= shift + 8 = 13 (shift 5: code 0.5 -> 2^(4-d), code 1.5 -> 2^(5-d) + 2^(4-d); both need
2^(4-d) >= 2^-9, the e4m3 subnormal step); larger spreads round to nearest-even (and flush to 0 below 2^-10).

Granularities (group of 32-blocks sharing a scale):
  b32    one scale per 32-block along K (bit-exact by construction)
  b128   one scale per 128 along K (4 blocks)         b512  per 512 along K (16 blocks)
  row    one scale per output channel (all of K)     expert  one scale per expert matrix
Layouts: "nk" keeps the checkpoint's [E, N, K]; "kn" stores [E, K, N] (K first, e.g. as the partition dim).
Scale shapes: nk -> [E, N, K/G]; kn -> [E, K/G, N]; row -> [E, N]; expert -> [E]. Scale dtype fp32 (exact powers
of two) or e8m0 (uint8, scale = 2^(byte - 127)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
BLOCK = 32
GRANULARITIES = {"b32": 32, "b128": 128, "b512": 512, "row": None, "expert": None}
LAYOUTS = ("nk", "kn")
TRN_E4M3_MAX = 240.0
_LUT = torch.tensor(E2M1_VALUES, dtype=torch.float32)
_LUT2 = torch.stack((_LUT.repeat(16), _LUT.repeat_interleave(16)), dim=-1)  # byte -> (low-nibble, high-nibble) values


def unpack_codes(blocks: torch.Tensor) -> torch.Tensor:
    """U8 [..., K/2] -> int64 E2M1 codes [..., K] (low nibble first)."""
    b = blocks.to(torch.int64)
    return torch.stack((b & 0xF, b >> 4), dim=-1).flatten(-2)


def e2m1_values(blocks: torch.Tensor) -> torch.Tensor:
    """U8 [..., K/2] -> fp32 E2M1 values [..., K] (low nibble first), unscaled."""
    return _LUT2[blocks.to(torch.int64)].flatten(-2)


def dequant(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact MXFP4 dequant to fp32: [..., N, K/2] U8 + [..., N, K/32] U8 -> [..., N, K] fp32."""
    v = e2m1_values(blocks)
    *lead, K = v.shape
    p = _pow2(scales.to(torch.int32) - 127)  # exact (E8M0 range 2^-127..2^127 fits fp32 incl. subnormal)
    return (v.view(*lead, K // BLOCK, BLOCK) * p.unsqueeze(-1)).view(*lead, K)


def _pow2(n: torch.Tensor) -> torch.Tensor:
    """Exact 2^n as fp32 for integer n (fp64 exp2 is exact; fp32 holds 2^-149..2^127)."""
    return torch.exp2(n.to(torch.float64)).to(torch.float32)


def block_nonzero(blocks: torch.Tensor) -> torch.Tensor:
    """[..., N, K/2] U8 -> bool [..., N, K/32]: block has a non-zero code (codes 0 and 8 are +-0)."""
    *lead, Kh = blocks.shape
    return ((blocks & 0x77) != 0).view(*lead, Kh // (BLOCK // 2), BLOCK // 2).any(-1)


def group_size(gran: str, K: int) -> int:
    """Number of K elements sharing one scale (row/expert -> K, expert also spans N)."""
    g = GRANULARITIES[gran]
    return K if g is None else g


def group_exponent(scales: torch.Tensor, nz: torch.Tensor, gran: str) -> torch.Tensor:
    """Per-group shared exponent g (int32) = max E8M0 exponent of the group's non-zero blocks (0 if none).
    Shapes: b* -> [..., N, K/G]; row -> [..., N]; expert -> [...]. Input scales/nz are [..., N, K/32]."""
    e = torch.where(nz, scales.to(torch.int32), torch.full_like(scales, -1, dtype=torch.int32))
    nb = e.shape[-1]
    if gran == "row":
        g = e.amax(-1)
    elif gran == "expert":
        g = e.flatten(-2).amax(-1)
    else:
        per = GRANULARITIES[gran] // BLOCK
        assert nb % per == 0, (gran, nb)
        g = e.view(*e.shape[:-1], nb // per, per).amax(-1)
    return g.clamp_min(0)


def _expand_group_to_blocks(g: torch.Tensor, gran: str, nb: int) -> torch.Tensor:
    """Group exponent -> per-32-block [..., N, K/32]."""
    if gran == "row":
        return g.unsqueeze(-1).expand(*g.shape, nb)
    if gran == "expert":
        return g[..., None, None]
    per = GRANULARITIES[gran] // BLOCK
    return g.repeat_interleave(per, dim=-1)


@dataclass
class Fp8Encoded:
    w: torch.Tensor  # float8_e4m3fn, layout per `layout`
    scale: torch.Tensor  # fp32 or uint8 (e8m0), shape per granularity/layout
    gran: str
    layout: str
    shift: int


def encode_fp8(blocks: torch.Tensor, scales: torch.Tensor, gran: str = "b32", shift: int = 5, layout: str = "nk",
               scale_dtype: str = "f32") -> Fp8Encoded:
    """MXFP4 [..., N, K/2] + [..., N, K/32] -> FP8 E4M3 with one power-of-two scale per group (see module doc)."""
    assert gran in GRANULARITIES and layout in LAYOUTS and scale_dtype in ("f32", "e8m0")
    assert 6.0 * 2.0**shift <= TRN_E4M3_MAX, "shift too large for Trainium e4m3 (max 240)"
    assert int((scales == 255).sum()) == 0, "E8M0 NaN scale"
    nz = block_nonzero(blocks)
    g = group_exponent(scales, nz, gran)
    nb = scales.shape[-1]
    d = (scales.to(torch.int32) - _expand_group_to_blocks(g, gran, nb)).clamp_min(-40)  # <= 0 for non-zero blocks
    d = torch.where(nz, d, torch.zeros_like(d))
    v = e2m1_values(blocks)
    *lead, K = v.shape
    mult = _pow2((d + shift).clamp_min(-60))
    w = (v.view(*lead, nb, BLOCK) * mult.unsqueeze(-1)).view(*lead, K).to(torch.float8_e4m3fn)  # RNE
    se = g - 127 - shift  # scale exponent
    if scale_dtype == "f32":
        s = _pow2(se.clamp_min(-149))
    else:
        s = (se + 127).clamp(0, 254).to(torch.uint8)
    if layout == "kn":
        w = w.transpose(-1, -2).contiguous()
        if gran in ("b32", "b128", "b512"):
            s = s.transpose(-1, -2).contiguous()
    return Fp8Encoded(w, s, gran, layout, shift)


def scale_to_f32(s: torch.Tensor) -> torch.Tensor:
    return _pow2(s.to(torch.int32) - 127) if s.dtype == torch.uint8 else s.float()


def decode_fp8(enc: Fp8Encoded) -> torch.Tensor:
    """FP8 + scales -> fp32 in the checkpoint's [..., N, K] orientation (exact products)."""
    w = enc.w.float()
    s = scale_to_f32(enc.scale)
    if enc.layout == "kn":
        w = w.transpose(-1, -2)
        if enc.gran in ("b32", "b128", "b512"):
            s = s.transpose(-1, -2)
    *lead, K = w.shape
    if enc.gran == "row":
        return w * s.unsqueeze(-1)
    if enc.gran == "expert":
        return w * s[..., None, None]
    G = GRANULARITIES[enc.gran]
    return (w.reshape(*lead, K // G, G) * s.unsqueeze(-1)).reshape(*lead, K)


def error_stats(ref: torch.Tensor, approx: torch.Tensor) -> dict:
    """Relative Frobenius error, max abs error, max abs error / max |ref|, fraction of changed / flushed elements."""
    diff = (approx.double() - ref.double())
    rn = float(ref.double().norm())
    changed = diff != 0
    flushed = (approx == 0) & (ref != 0)
    nnz = int((ref != 0).sum())
    return {
        "rel_fro": float(diff.norm()) / rn if rn > 0 else 0.0,
        "max_abs": float(diff.abs().max()),
        "max_abs_rel_to_absmax": float(diff.abs().max()) / max(float(ref.abs().max()), 1e-300),
        "frac_changed": int(changed.sum()) / max(nnz, 1),
        "frac_flushed": int(flushed.sum()) / max(nnz, 1),
        "nnz": nnz,
        "numel": ref.numel(),
    }


def spread_stats(scales: torch.Tensor, nz: torch.Tensor) -> dict:
    """Exponent spread d = (group max) - (block exponent) over non-zero blocks, for every granularity: histogram
    summary + fraction of blocks with d > 13 (may be inexact at shift 5) and d > 8."""
    out = {}
    nb = scales.shape[-1]
    e = scales.to(torch.int32)
    for gran in GRANULARITIES:
        if gran == "b32":
            continue
        g = _expand_group_to_blocks(group_exponent(scales, nz, gran), gran, nb)
        d = (g - e)[nz].to(torch.int64)
        if d.numel() == 0:
            continue
        hist = torch.bincount(d.clamp(0, 31), minlength=32)
        out[gran] = {
            "max": int(d.max()), "mean": float(d.double().mean()),
            "p99": int(torch.quantile(d[:: max(1, d.numel() // 2_000_000)].double(), 0.99)),
            "frac_gt13": float((d > 13).double().mean()), "frac_gt12": float((d > 12).double().mean()), "frac_gt8": float((d > 8).double().mean()),
            "hist_0_31": hist.tolist(),
        }
    return out


def nbytes_per_scale(scale_dtype: str) -> int:
    return 4 if scale_dtype == "f32" else 1


def check_exactness_bound(shift: int = 5) -> int:
    """Largest block-exponent spread d for which every E2M1 value is exact in e4m3 at `shift` (13 for shift 5)."""
    # smallest bit of any E2M1 value (0.5 = 2^-1, 1.5 = 2^0 + 2^-1) scaled by 2^(shift-d) must be >= 2^-9
    return shift + 8
