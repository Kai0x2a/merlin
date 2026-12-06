"""MXFP4 decode and FP8 re-encode: synthetic properties + exactness on sampled real experts (skipped without weights).

Real-weight tests read $ERGO_MODEL_DIR (default /scratch/models/ergo/mxfp4) and, if present, the converted
$ERGO_FP8_DIR (default /scratch/models/ergo/fp8-row-kn). Run in the dev image with the model mounted, e.g.
  docker run --rm -v $PWD:/work:ro -w /work -e PYTHONPATH=/work -v /scratch/models/ergo:/vibesys/mounts/ergo-model:ro \
      ergo-dev:local python -m pytest -q tests/test_weights_fp8.py
"""

import json
import os

import pytest
import torch

from merlin.serving.ergo.weights import mxfp4 as M

MODEL = os.environ.get("ERGO_MODEL_DIR", "/scratch/models/ergo/mxfp4")
FP8 = os.environ.get("ERGO_FP8_DIR", "/scratch/models/ergo/fp8-row-kn")
HAVE_MODEL = os.path.exists(os.path.join(MODEL, "model.safetensors.index.json"))


def _rand_mx(E=2, N=64, K=1024, exp_lo=100, exp_hi=125, seed=0):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(exp_lo, exp_hi + 1, (E, N, K // 32), generator=g, dtype=torch.int32).to(torch.uint8)
    return blocks, scales


def test_nibble_order_and_scale_bias():
    # byte 0x72: low nibble 2 (=1.0) is element 0, high nibble 7 (=6.0) is element 1; E8M0 127 -> 2^0, 128 -> 2^1
    blocks = torch.zeros(1, 1, 16, dtype=torch.uint8)
    blocks[0, 0, 0] = 0x72
    blocks[0, 0, 1] = 0x9F  # low F = -6.0 (element 2), high 9 = -0.5 (element 3)
    for s, mul in ((127, 1.0), (128, 2.0), (120, 2.0**-7)):
        v = M.dequant(blocks, torch.full((1, 1, 1), s, dtype=torch.uint8))
        assert v[0, 0, :4].tolist() == [1.0 * mul, 6.0 * mul, -6.0 * mul, -0.5 * mul]
        assert float(v[0, 0, 4:].abs().sum()) == 0.0


@pytest.mark.parametrize("gran", list(M.GRANULARITIES))
@pytest.mark.parametrize("layout", M.LAYOUTS)
def test_exact_when_spread_le_13(gran, layout):
    # exponents within a whole expert span 14 values (d <= 13) -> every granularity is exact
    b, s = _rand_mx(exp_lo=110, exp_hi=123)
    ref = M.dequant(b, s)
    enc = M.encode_fp8(b, s, gran, layout=layout)
    st = M.error_stats(ref, M.decode_fp8(enc))
    assert st["max_abs"] == 0.0 and st["frac_changed"] == 0.0, st
    assert float(enc.w.float().abs().max()) <= 6 * 2**5  # Trainium-safe range
    assert int(((enc.w.view(torch.uint8) >> 3) & 0xF).max()) <= 14  # no exponent-15 bytes (inf/nan on Trainium)


def test_b32_exact_for_any_spread_and_coarse_inexact_beyond_13():
    b, s = _rand_mx(exp_lo=1, exp_hi=250)  # 6 * 2^(254-127) overflows fp32
    ref = M.dequant(b, s)
    st = M.error_stats(ref, M.decode_fp8(M.encode_fp8(b, s, "b32")))
    assert st["max_abs"] == 0.0
    st_row = M.error_stats(ref, M.decode_fp8(M.encode_fp8(b, s, "row")))
    assert st_row["frac_changed"] > 0  # spreads >> 13 inside a row must lose small blocks
    # but the error stays below the largest block's lowest representable step (2^-10 * row scale * 2^5)
    assert st_row["rel_fro"] < 1e-3


def test_spread_threshold_is_13():
    assert M.check_exactness_bound(5) == 13
    for d, exact in ((13, True), (14, False)):
        blocks = torch.full((1, 1, 32), 0x33, dtype=torch.uint8)  # all codes 3 = 1.5
        scales = torch.tensor([[[127 + d, 127]]], dtype=torch.uint8)
        ref = M.dequant(blocks, scales)
        dec = M.decode_fp8(M.encode_fp8(blocks, scales, "row"))
        assert torch.equal(dec, ref) == exact, d


def test_scale_dtype_e8m0_matches_f32_and_deterministic():
    b, s = _rand_mx(seed=3)
    for gran in M.GRANULARITIES:
        e1 = M.encode_fp8(b, s, gran, scale_dtype="f32")
        e2 = M.encode_fp8(b, s, gran, scale_dtype="e8m0")
        assert torch.equal(M.decode_fp8(e1), M.decode_fp8(e2))
        e3 = M.encode_fp8(b, s, gran, scale_dtype="f32")
        assert torch.equal(e1.w.view(torch.uint8), e3.w.view(torch.uint8)) and torch.equal(e1.scale, e3.scale)


def test_zero_blocks_do_not_set_group_scale():
    b, s = _rand_mx(E=1, N=4, K=128, exp_lo=110, exp_hi=112)
    b[0, 0, :16] = 0  # first block all zeros ...
    s[0, 0, 0] = 200  # ... with a huge exponent: must be ignored
    ref = M.dequant(b, s)
    assert torch.equal(M.decode_fp8(M.encode_fp8(b, s, "row")), ref)


# ------------------------------------------------------------------------------------------ real weights


def _real(L, proj, experts):
    from safetensors import safe_open

    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    name = f"layers.{L}.feed_forward.{proj}"
    with safe_open(os.path.join(MODEL, idx[name]), "pt") as f:
        b = torch.cat([f.get_slice(name)[e:e + 1] for e in experts])
    with safe_open(os.path.join(MODEL, idx[name + "_scale"]), "pt") as f:
        s = torch.cat([f.get_slice(name + "_scale")[e:e + 1] for e in experts])
    return b, s


SAMPLES = [(1, (0, 255)), (32, (17,)), (63, (128, 201))]


@pytest.mark.skipif(not HAVE_MODEL, reason="MXFP4 checkpoint not mounted")
@pytest.mark.parametrize("L,experts", SAMPLES)
@pytest.mark.parametrize("proj", ["up_proj", "down_proj"])
def test_real_experts_b32_and_row_exact(L, experts, proj):
    b, s = _real(L, proj, experts)
    assert int((s == 255).sum()) == 0
    ref = M.dequant(b, s)
    for gran in ("b32", "row"):
        enc = M.encode_fp8(b, s, gran)
        assert torch.equal(M.decode_fp8(enc), ref), (L, proj, gran)


@pytest.mark.skipif(not (HAVE_MODEL and os.path.exists(os.path.join(FP8, "fp8_manifest.json"))),
                    reason="converted FP8 checkpoint not present")
@pytest.mark.parametrize("L,experts", SAMPLES)
@pytest.mark.parametrize("proj", ["up_proj", "down_proj"])
def test_converted_checkpoint_matches_mxfp4(L, experts, proj):
    from merlin.serving.ergo.weights.checkpoint import Checkpoint

    fp8, mx = Checkpoint(FP8), Checkpoint(MODEL)
    for e in experts:
        assert torch.equal(fp8.expert_weight_f32(L, proj, e), mx.expert_weight_f32(L, proj, e)), (L, proj, e)
    # non-expert tensors are copied bit for bit
    for n in (f"layers.{L}.attention.wqkv.weight", f"layers.{L}.feed_forward.expert_output_norm.scale"):
        assert torch.equal(fp8.get(n), mx.get(n))


@pytest.mark.skipif(not (HAVE_MODEL and os.path.exists(os.path.join(FP8, "fp8_manifest.json"))),
                    reason="converted FP8 checkpoint not present")
def test_fp8_expert_reader_api():
    from merlin.serving.ergo.weights.checkpoint import Checkpoint
    from merlin.serving.ergo.weights.fp8 import FP8ExpertReader

    up, down = FP8ExpertReader(FP8).dequant_expert(63, 3)
    assert up.shape == (4096, 8192) and down.shape == (8192, 4096) and up.dtype == torch.float32
    mx = Checkpoint(MODEL)
    assert torch.equal(up, mx.expert_weight_f32(63, "up_proj", 3))
    assert torch.equal(down, mx.expert_weight_f32(63, "down_proj", 3))
