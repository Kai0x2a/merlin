"""`moe_combine_nki.route_owner_sum` (NKI simulator, LNC2) against the fp32 route sum."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731


@pytest.mark.parametrize("T", [5, 130, 256])
def test_route_owner_sum(T):
    from merlin.serving.ergo.neuron.ops.moe_combine_nki import route_owner_sum

    g = torch.Generator().manual_seed(T)
    K, H = 8, 4096
    o = torch.randn(T, K, H, generator=g).to(torch.bfloat16)
    w = torch.rand(T, K, generator=g).to(torch.bfloat16).float()
    w[0, 3] = 0.0
    out = nki.simulate(nki.jit(route_owner_sum))[2](bf(o.view(T, K * H)), w.numpy())
    got = torch.from_numpy(np.asarray(out, dtype=np.float32))
    ref = (o.float() * w.unsqueeze(-1)).sum(1)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-5), (got - ref).abs().max()
