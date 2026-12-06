import math

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.ergo.reference import mxfp4, ops
from merlin.serving.ergo.reference.weights import fp8_e4m3_reencode


def test_mxfp4_nibble_order_and_scale():
    # byte 0x2B: low nibble 0xB = -1.5, high nibble 0x2 = 1.0; scale 128 -> x2
    q = torch.tensor([[0x2B] + [0] * 15], dtype=torch.uint8)
    s = torch.tensor([[128]], dtype=torch.uint8)
    w = mxfp4.dequant_torch(q, s)
    assert w.shape == (1, 32)
    assert w[0, 0].item() == -3.0 and w[0, 1].item() == 2.0 and w[0, 2:].abs().sum() == 0


@pytest.mark.parametrize("N,K", [(64, 256), (8, 4096)])
def test_mxfp4_fast_path_bit_identical(N, K):
    g = torch.Generator().manual_seed(0)
    q = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(100, 140, (N, K // 32), dtype=torch.uint8, generator=g)
    a = mxfp4.dequant_torch(q, s)
    b = mxfp4.dequant(q, s)
    assert torch.equal(a, b)
    # bf16 is exact too
    assert torch.equal(a.bfloat16().float(), a)


def test_mxfp4_quantize_roundtrip_exact_on_grid():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(16, 128, generator=g)
    q, s = mxfp4.quantize_ref(w)
    d = mxfp4.dequant_torch(q, s)
    q2, s2 = mxfp4.quantize_ref(d)
    assert torch.equal(mxfp4.dequant_torch(q2, s2), d)
    assert (d - w).abs().max() <= w.abs().max() * 0.25 + 1e-6


def test_rms_norm_matches_torch():
    x = torch.randn(5, 64)
    w = torch.randn(64)
    torch.testing.assert_close(ops.rms_norm(x, w, 1e-12), F.rms_norm(x, (64,), w, 1e-12), rtol=1e-6, atol=1e-6)


def test_residual_gate_variance_preserving_and_sglang_form():
    w = torch.linspace(-30, 30, 1001)
    a, b = ops.residual_gate_coefs(w)
    torch.testing.assert_close(a * a + b * b, torch.ones_like(a), rtol=1e-5, atol=1e-5)
    # sglang-neuron's numerically stable form of the residual coefficient
    rc = torch.where(w < 1.0, torch.sqrt(1.0 - a * a), a * torch.sqrt(2.0 * torch.exp(-w) + torch.exp(-2.0 * w)))
    torch.testing.assert_close(b, rc, rtol=1e-4, atol=1e-6)


def test_rope_is_complex_rotation_of_adjacent_pairs():
    D, theta = 16, 1e6
    pos = torch.tensor([0, 1, 7, 123456, 1048575])
    cos, sin = ops.rope_cos_sin(pos, D, theta)
    x = torch.randn(len(pos), 3, D)
    y = ops.apply_rope(x, cos, sin)
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    ang = pos.double()[:, None] * inv.double()[None]
    z = torch.view_as_complex(x.double().reshape(len(pos), 3, D // 2, 2).contiguous())
    ref = torch.view_as_real(z * torch.polar(torch.ones_like(ang), ang)[:, None]).reshape(len(pos), 3, D).float()
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("window", [None, 5])
@pytest.mark.parametrize("past", [0, 3, 11])
def test_blocked_attention_matches_naive(window, past):
    g = torch.Generator().manual_seed(2)
    T, Hq, Hkv, D = 13, 8, 2, 16
    S = T + (past if window is None else min(past, window - 1))
    q = torch.randn(T, Hq, D, generator=g)
    k = torch.randn(S, Hkv, D, generator=g)
    v = torch.randn(S, Hkv, D, generator=g)
    q_pos = torch.arange(past, past + T)
    k_pos = torch.arange(past + T - S, past + T)
    ref = ops.attention_naive(q, k, v, q_pos, k_pos, window, 0.25)
    for block in (1, 4, 1024):
        out = ops.attention(q, k, v, q_pos, k_pos, window, 0.25, block=block)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_local_window_counts_self():
    # window w: query at position p sees keys p-w+1 .. p (w keys). One-hot values reveal which keys got weight.
    T, w = 10, 4
    q = torch.zeros(T, 1, T)
    k = torch.zeros(T, 1, T)
    v = torch.zeros(T, 1, T)
    v[torch.arange(T), 0, torch.arange(T)] = 1.0
    out = ops.attention(q, k, v, torch.arange(T), torch.arange(T), w, 1.0)
    row = out[9, 0]
    assert torch.allclose(row[6:], torch.full((4,), 0.25)) and row[:6].abs().sum() == 0


def test_router_selection_uses_bias_weights_do_not():
    x = torch.randn(4, 32)
    gw = torch.randn(32, 16)
    bias = torch.zeros(16)
    bias[3] = 100.0          # expert 3 always selected, but its weight is its own (unbiased) score
    w, ids, scores = ops.router(x, gw, bias, 4, math.sqrt(8))
    assert (ids == 3).any(-1).all()
    sel = scores.gather(1, ids)
    torch.testing.assert_close(w, sel / sel.sum(-1, keepdim=True) * math.sqrt(8))
    torch.testing.assert_close(w.sum(-1), torch.full((4,), math.sqrt(8)))


def test_fp8_reencode_exact_for_mxfp4_with_narrow_spread():
    g = torch.Generator().manual_seed(3)
    q, s = mxfp4.quantize_ref(torch.randn(8, 128, generator=g))
    w = mxfp4.dequant_torch(q, s)
    assert torch.equal(fp8_e4m3_reencode(w, 128), w)


@pytest.mark.parametrize("R", [1, 3, 8])
def test_mxfp4_fused_gemm_matches_dequant_matmul(R):
    g = torch.Generator().manual_seed(4)
    q = torch.randint(0, 256, (48, 128), dtype=torch.uint8, generator=g)
    s = torch.randint(115, 135, (48, 8), dtype=torch.uint8, generator=g)
    x = torch.randn(R, 256, generator=g)
    y = mxfp4.gemm(x, q, s)
    if y is None:
        pytest.skip("no C compiler")
    torch.testing.assert_close(y, x @ mxfp4.dequant_torch(q, s).T, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("block", [128, None])
def test_fast_fp8_standin_matches_generic_cast(block):
    from merlin.serving.ergo.reference.experts import MXFP4toFP8Experts
    g = torch.Generator().manual_seed(5)
    q = torch.randint(0, 256, (16, 256), dtype=torch.uint8, generator=g)
    s = torch.randint(100, 130, (16, 16), dtype=torch.uint8, generator=g)     # wide spread: some blocks inexact
    src = MXFP4toFP8Experts.__new__(MXFP4toFP8Experts)
    src.block, src.stats = block, {"blocks": 0, "inexact_blocks": 0}
    got = src._conv(q, s, torch.empty(16, 512))
    w = mxfp4.dequant_torch(q, s)
    per = 16 if block is None else block // 32
    smax = s.view(16, -1, per).int().amax(-1, keepdim=True).expand(16, 16 // per, per).reshape(16, 16)
    sc = torch.exp2((smax - 127 - 6).float()).repeat_interleave(32, dim=1)
    want = (w / sc).to(torch.float8_e4m3fn).float() * sc
    assert src.stats["inexact_blocks"] > 0
    assert torch.equal(got, want)
