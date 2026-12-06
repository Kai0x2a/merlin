# Usage (in ergo-dev:local, model mounted): python -I scripts/moe_fp8_scale_check.py <shard.safetensors> layers.<L>.feed_forward.<up_proj|down_proj> <n_experts> [stride]
"""Exactness of MXFP4 (per-32 E8M0 scales) -> Trainium FP8 e4m3 (max 240, subnormal step 2^-9) with coarser scales.

For each candidate group (scale shared by a group of output-rows x K-elements), pick the power-of-two group scale
2^g that makes the largest element fit (max |q| <= 240 when shifted) and count elements whose value q*2^(e-g) is not
exactly representable in e4m3 (rounded to nearest) plus the relative Frobenius error.
"""
import sys, json, torch
from safetensors import safe_open

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)

def dequant_parts(blocks, scales):
    # blocks [R, K/2] u8, scales [R, K/32] u8 -> fp4 values [R, K] fp32, exponents [R, K/32] int
    lo = FP4[(blocks & 0xF).long()]; hi = FP4[(blocks >> 4).long()]
    v = torch.stack([lo, hi], -1).reshape(blocks.shape[0], -1)
    return v, scales.long() - 127

def e4m3_round(x):
    # round fp32 to trainium e4m3 (IEEE-like, bias 7, max 240), saturating
    return x.clamp(-240, 240).to(torch.float8_e4m3fn).to(torch.float32)

def analyze(v, e, row_grp, k_grp):
    R, K = v.shape
    ex = e.repeat_interleave(32, 1).float()                      # per-element exponent
    w = v * torch.exp2(ex)                                        # exact fp32 weight
    # group max of exponent where the block has a nonzero value; scale so that 6*2^(e-g) <= 240 -> g >= e - 5.3
    nz = (v != 0)
    blockmax = torch.where(nz, ex, torch.full_like(ex, -1e9))
    if k_grp is None: k_grp = K
    gm = blockmax.reshape(R // row_grp, row_grp, K // k_grp, k_grp).amax(dim=(1, 3))   # [R/rg, K/kg]
    # choose g: largest |v|*2^(e) / 2^g <= 240 -> pick g = ceil(log2(max|w| / 240))
    absw = w.abs().reshape(R // row_grp, row_grp, K // k_grp, k_grp).amax(dim=(1, 3))
    g = torch.ceil(torch.log2(absw.clamp_min(1e-38) / 240.0))
    G = g.repeat_interleave(row_grp, 0).repeat_interleave(k_grp, 1)
    q = w * torch.exp2(-G)
    qr = e4m3_round(q)
    inexact = ((qr != q) & nz).sum().item()
    err = ((qr * torch.exp2(G) - w).norm() / w.norm()).item()
    return inexact / nz.sum().item(), err

GRAN = [("per_channel", 1, None)]

def main(path, name, n_exp, stride=1):
    out = []
    with safe_open(path, "pt") as f:
        B = f.get_slice(name); S = f.get_slice(name + "_scale")
        for ex in range(0, n_exp, stride):
            blocks = B[ex]; scales = S[ex]
            v, e = dequant_parts(blocks, scales)
            row = {"name": name, "expert": ex, "shape": list(v.shape),
                   "exp_range": [int(e.min()), int(e.max())]}
            for lab, rg, kg in GRAN:
                frac, err = analyze(v, e, rg, kg)
                row[lab] = {"inexact_frac": frac, "rel_err": err}
            print(json.dumps(row), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
