"""`moe_ffn2_nki.expert_ffn` (G items per iteration, no down scale) under the NKI CPU simulator (LNC2 grid)."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe_layout  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import ref_items, synthetic  # noqa: E402

bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
f8 = lambda t: bf(t) if t.dtype == torch.bfloat16 else t.contiguous().view(torch.uint8).numpy().view(  # noqa: E731
    ml_dtypes.float8_e4m3)


def run_sim2(x, up, up_s, down, item_e, n_iter, G, **kw):
    from merlin.serving.ergo.neuron.ops.moe_ffn2_nki import expert_ffn

    ka = moe_layout.kernel_args(up, up_s, down, torch.ones(up.shape[0], up.shape[1]))
    W, Tb, H = x.shape
    xin = moe_layout.x_items_t(x) if kw.get("xt") else x.reshape(W, Tb * H)
    y = nki.simulate(nki.jit(expert_ffn))[2](bf(xin), f8(ka["up"]), ka["up_s2t"].numpy(),
                                             f8(ka["down"]), item_e[:W].numpy(),
                                             np.array([[n_iter]], dtype=np.int32), G=G, H=H, **kw)
    return torch.from_numpy(np.asarray(y, dtype=np.float32)).view(2, W, Tb, H)


@pytest.mark.parametrize("E_L,H,I,W,Tb,G,n_iter,bfw", [
    (3, 2048, 512, 4, 4, 1, 3, False), (3, 2048, 512, 4, 4, 2, 2, False), (3, 2048, 256, 6, 3, 3, 1, False),
    (2, 2048, 128, 4, 2, 4, 1, False), (2, 2048, 1024, 2, 128, 1, 2, False), (2, 2048, 512, 4, 8, 2, 2, True)])
def test_expert_ffn_sim(E_L, H, I, W, Tb, G, n_iter, bfw):
    x, up, up_s, down, dn_s, item_e, _ = synthetic(E_L, H, I, W, Tb, W, seed=E_L * 5 + Tb + G, bf16_weights=bfw)
    y = run_sim2(x, up, up_s, down, item_e, n_iter, G).sum(0)
    n = n_iter * G
    ref = ref_items(x, up, up_s, down, torch.ones_like(dn_s), item_e, n)
    err = ((y[:n] - ref).norm() / ref.norm()).item()
    assert err < 2e-3, err


@pytest.mark.parametrize("Tb,G", [(4, 2), (1, 1), (32, 2)])
def test_expert_ffn_xt_sim(Tb, G):
    E_L, H, I, W = 3, 2048, 256, 4
    x, up, up_s, down, dn_s, item_e, _ = synthetic(E_L, H, I, W, Tb, W, seed=Tb + 11)
    y = run_sim2(x, up, up_s, down, item_e, W // G, G, xt=True).sum(0)
    ref = ref_items(x, up, up_s, down, torch.ones_like(dn_s), item_e, W)
    err = ((y - ref).norm() / ref.norm()).item()
    assert err < 2e-3, err


@pytest.mark.parametrize("I,Tb,G,hq", [(512, 4, 2, 1024), (256, 8, 4, 1024), (1024, 2, 2, 2048), (128, 3, 3, 1024)])
def test_expert_ffn_pipe_sim(I, Tb, G, hq):
    E_L, H, W = 3, 2048, 2 * G
    x, up, up_s, down, dn_s, item_e, _ = synthetic(E_L, H, I, W, Tb, W, seed=I + Tb + G)
    y = run_sim2(x, up, up_s, down, item_e, 2, G, xt=True, pipe=True, hq=hq).sum(0)
    ref = ref_items(x, up, up_s, down, torch.ones_like(dn_s), item_e, W)
    err = ((y - ref).norm() / ref.norm()).item()
    assert err < 2e-3, err
