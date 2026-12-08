"""Native-MXFP4 expert probe (issue #46): host packing round trip against `reference.mxfp4.dequant`, and the NKI
kernel under the CPU simulator (LNC2 grid) against the exact MXFP4 oracle."""
from __future__ import annotations

import os

import numpy as np
import pytest

from merlin.serving.ergo.neuron.ops import moe_mxfp4_layout as L

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


def rand_expert(rng, I, H, lo=112, hi=124):
    return (rng.integers(0, 256, (I, H // 2), dtype=np.uint8), rng.integers(lo, hi, (I, H // 32), dtype=np.uint8),
            rng.integers(0, 256, (H, I // 2), dtype=np.uint8), rng.integers(lo, hi, (H, I // 32), dtype=np.uint8))


def test_pack_tiles_roundtrip():
    code = np.random.default_rng(0).integers(0, 16, (5, 2048)).astype(np.uint8)
    assert np.array_equal(L.unpack_tiles(L.pack_tiles(code)), code)


def test_dequant_matches_reference_module():
    ref = pytest.importorskip("merlin.serving.ergo.reference.mxfp4")
    rng = np.random.default_rng(1)
    q4, s, _, _ = rand_expert(rng, 64, 128)
    import torch

    want = ref.dequant(torch.from_numpy(q4), torch.from_numpy(s)).float().numpy()
    got = L.dequant(L.unpack_nibbles(q4), np.repeat(s, 32, -1))
    assert np.array_equal(got, want)


def test_pack_expert_sizes():
    H, I = 4096, 4096
    d = L.pack_expert(*rand_expert(np.random.default_rng(2), I, H))
    assert d["upq"].size == 2 * 128 * (H // 128) * 1024 and d["dnq"].size == 2 * 128 * (H // 2048) * 16 * 1024
    assert d["ups"].size == 2 * 128 * (H // 4096) * 2048 and d["dns"].size == 2 * 128 * H


def test_kernel_matches_reference_sim():
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from merlin.serving.ergo.neuron.ops.moe_mxfp4_probe_nki import expert_ffn_mxfp4

    H, I, Tb, W, E_L = 4096, 4096, 4, 2, 2
    rng = np.random.default_rng(3)
    experts = [rand_expert(rng, I, H) for _ in range(E_L)]
    packed = [L.pack_expert(*e) for e in experts]
    args = {k: np.stack([p[k] for p in packed]) for k in packed[0]}
    x = (rng.standard_normal((W, Tb, H)) * 0.3).astype(ml_dtypes.bfloat16)
    xk = np.stack([L.x_perm(x[w]) for w in range(W)]).reshape(W, Tb * H)
    item_e = np.array([[1], [0], [0]], np.int32)
    n_items = np.array([[W]], np.int32)
    f = nki.simulate(nki.jit(expert_ffn_mxfp4))[2]
    y = np.asarray(f(xk, args["upq"], args["ups"], args["dnq"], args["dns"], item_e, n_items))
    y = y.reshape(2, W, Tb, H).sum(0)  # the two programs' partial sums
    for w in range(W):
        ref = L.reference(x[w], *experts[int(item_e[w, 0])])
        rel = np.linalg.norm(y[w] - ref) / np.linalg.norm(ref)
        assert np.isfinite(y[w]).all() and rel < 2e-3, (w, rel)


def test_kernel_bench_op_sim():
    pytest.importorskip("nki")
    pytest.importorskip("ml_dtypes")
    from merlin.serving.ergo.sim.kernel_bench import run_kernel_bench

    row = run_kernel_bench("moe_mxfp4_probe", backend="sim", tiny=True)
    assert row.parity_rel_l2 < 2e-3 and row.parity_max_abs > 0
