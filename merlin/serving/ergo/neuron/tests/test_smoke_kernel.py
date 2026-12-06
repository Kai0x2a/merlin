"""The bring-up NKI kernel under the NKI CPU simulator (no device)."""
import numpy as np
import pytest

nki = pytest.importorskip("nki")


def test_add_scalar_simulated():
    from merlin.serving.ergo.neuron.smoke.add_kernel import add_scalar

    x = np.arange(128 * 256, dtype=np.float32).reshape(128, 256) / 7.0
    out = nki.simulate(nki.jit(add_scalar))[2](x, 2.5)
    np.testing.assert_array_equal(np.asarray(out), x + np.float32(2.5))
