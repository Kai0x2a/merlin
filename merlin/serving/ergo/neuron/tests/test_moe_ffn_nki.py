"""`moe_ffn_nki.expert_ffn_tkg` under the NKI CPU simulator (LNC2 grid) against a torch emulation of its math."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe_layout  # noqa: E402


def rand_fp8(g, *shape, amp=60.0):
    """Random FP8 e4m3 weights within the Trainium range (|w| <= 240), as torch float8_e4m3fn."""
    return (torch.randn(*shape, generator=g) * amp).clamp(-240, 240).to(torch.float8_e4m3fn)


def rand_pow2(g, *shape, lo=-14, hi=-6):
    return torch.exp2(torch.randint(lo, hi, shape, generator=g).float())


def synthetic(E_L, H, I, W, Tb, n_items, seed=0, empty_rows=True, bf16_weights=False):
    g = torch.Generator().manual_seed(seed)
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    up_s, dn_s = rand_pow2(g, E_L, I), rand_pow2(g, E_L, H, lo=-10, hi=-2)
    if bf16_weights:  # shared expert / dense FFN: BF16 weights, unit scales
        up, down = (up.float() * 2.0 ** -10).to(torch.bfloat16), (down.float() * 2.0 ** -6).to(torch.bfloat16)
        up_s, dn_s = torch.ones_like(up_s), torch.ones_like(dn_s)
    x = (torch.randn(W, Tb, H, generator=g)).to(torch.bfloat16)
    if empty_rows and Tb > 1:  # an expert's last item is padded with zero rows
        x[:, Tb - 1] = 0
    item_e = torch.randint(0, E_L, (W + 1, 1), generator=g, dtype=torch.int32)
    return x, up, up_s, down, dn_s, item_e, torch.tensor([[n_items]], dtype=torch.int32)


def ref_items(x, up, up_s, down, dn_s, item_e, n):
    """fp32 emulation: z = x @ up (exact products, fp32 sums), h = bf16(relu(z * s)^2), y = (h @ down) * dn_s."""
    out = []
    for j in range(n):
        e = int(item_e[j, 0])
        z = x[j].float() @ up[e].float()
        h = (torch.relu(z * up_s[e]) ** 2).to(torch.bfloat16).float()
        out.append((h @ down[e].float()) * dn_s[e])
    return torch.stack(out)


def run_sim(x, up, up_s, down, dn_s, item_e, n_items):
    from merlin.serving.ergo.neuron.ops.moe_ffn_nki import expert_ffn_tkg

    ka = moe_layout.kernel_args(up, up_s, down, dn_s)
    W, Tb, H = x.shape
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    f8 = lambda t: bf(t) if t.dtype == torch.bfloat16 else t.contiguous().view(torch.uint8).numpy().view(  # noqa: E731
        ml_dtypes.float8_e4m3)  # the trn2 view of the FP8 bytes
    y = nki.simulate(nki.jit(expert_ffn_tkg))[2](
        bf(x.reshape(W, Tb * H)), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), ka["down_s"].numpy(),
        item_e.numpy(), n_items.numpy())
    return torch.from_numpy(np.asarray(y, dtype=np.float32)).view(2, W, Tb, H)


@pytest.mark.parametrize("E_L,H,I,W,Tb,n,bfw", [
    (3, 2048, 512, 4, 4, 3, False), (2, 2048, 1024, 2, 1, 2, False), (2, 4096, 256, 3, 8, 3, False),
    (2, 2048, 512, 2, 3, 2, False), (2, 2048, 512, 2, 128, 2, False),
    (1, 2048, 128, 1, 4, 1, False), (1, 2048, 192, 1, 4, 1, False),  # Ih 64 / 96 (TP-sliced shared expert)
    (1, 2048, 512, 1, 8, 1, True), (2, 2048, 128, 2, 2, 2, True)])  # BF16 weights
def test_expert_ffn_tkg_sim(E_L, H, I, W, Tb, n, bfw):
    args = synthetic(E_L, H, I, W, Tb, n, seed=E_L * 7 + Tb, bf16_weights=bfw)
    y = run_sim(*args)
    got = y.sum(0)[:n]
    ref = ref_items(*args[:-1], n)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 2e-3, err  # bf16 rounding of h differs only where the two-half fp32 sums round differently
    # zero rows stay exactly zero
    if Tb > 1:
        assert torch.all(got[:, -1] == 0)
