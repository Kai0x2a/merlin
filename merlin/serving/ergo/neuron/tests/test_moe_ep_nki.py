"""`moe_ep_nki.moe_ep_decode` (NKI simulator, LNC2) + `moe.ep_tables` against the CPU MoE reference (routed part)."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe, moe_layout  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2  # noqa: E402

bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731


def _first(out):
    """The kernel's routed output (the wide epilogue also returns its planes: wide_keep)."""
    return out[0] if isinstance(out, (tuple, list)) else out


def routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw):
    """fp32 emulation of the kernel's math for this core's routes (kernel rounding points)."""
    T, Hd = x.shape
    out = torch.zeros(T, Hd)
    for slot, e in enumerate(local.tolist()):
        t, k = torch.nonzero(ids == e, as_tuple=True)
        if len(t) == 0:
            continue
        z = x[t].float() @ up[slot].float()
        h = (torch.relu(z * up_s[slot]) ** 2).to(torch.bfloat16).float()
        y = (h @ down[slot].float()) * dn_s[slot]
        o = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-12) * nw[slot]).to(torch.bfloat16).float()
        out.index_add_(0, t, o * w[t, k].unsqueeze(1))
    return out


@pytest.mark.parametrize("T,G,seed", [(8, 1, 0), (5, 2, 1), (16, 2, 2)])
def test_moe_ep_decode_sim(T, G, seed):
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 2048, 512, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([1, 5, 9, 14])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=64, G=G)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), G=G)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err
    none = ~(ids.unsqueeze(-1) == local.view(1, 1, -1)).any(-1).any(-1)
    assert torch.all(got[none] == 0)


def test_expert_tp_split_and_finish_sim():
    """Two expert-TP ranks (I sliced in halves) run finish=False; their planes summed + route_finish == EP result."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode, route_finish

    g = torch.Generator().manual_seed(7)
    T, Hd, I, E, E_L, k = 6, 2048, 512, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([0, 3, 8, 11])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    RC = 32
    tb = moe.ep_tables(ids, w, local, RC=RC)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    tabs = [tb[n].numpy() for n in ("item_e", "item_src", "item_dst", "n_iter", "row_tok", "row_w", "row_slot")]
    parts = []
    for r in range(2):
        u, us, d, dsc = moe_layout.tp_slice(up, up_s, down, dn_s, r, 2)
        ka = moe_layout.kernel_args(u.contiguous(), us.contiguous(), d.contiguous(), dsc)
        yf = nki.simulate(nki.jit(moe_ep_decode))[2](bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(),
                                                        f8(ka["down"]), dn_s.numpy(), nw.numpy(), *tabs,
                                                        finish=False)
        parts.append(np.asarray(yf, dtype=np.float32))
    ysum = parts[0] + parts[1]  # the TP group's all-reduce of the folded plane
    out = nki.simulate(nki.jit(route_finish))[2](ysum, dn_s.numpy(), nw.numpy(), tabs[4], tabs[5], tabs[6], T=T)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


@pytest.mark.parametrize("T,seed", [(6, 3), (16, 4), (1, 5), (1, 6)])
def test_moe_ep_decode_allrows_sim(T, seed):
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 2048, 512, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([2, 6, 10, 13])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


@pytest.mark.parametrize("T,seed", [(6, 7), (1, 8)])
def test_moe_ep_decode_usplit_sim(T, seed):
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 2048, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    ids[0, 0] = 6 if not bool((ids[0] == 6).any()) else ids[0, 0]
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nsplit=2)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True, usplit=2)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


@pytest.mark.parametrize("T,seed,us", [(6, 9, 1), (3, 10, 2)])
def test_moe_ep_decode_long_runs_sim(T, seed, us):
    """EP long-run DMA layouts: up_run 8192 / nr_up 4 and the q-blocked down (dn_qb)."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 4096, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    if not bool((ids[0] == 6).any()):
        ids[0, 0] = 6
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nsplit=us, qblocked=True)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True, usplit=us,
        up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


def routed_ref_fp8act(x, ids, w, local, up, up_s, down, dn_s, nw, nprog: int = 2, quant_h: bool = True):
    """`routed_ref` with the kernel's fp8_act rounding points: x per row / E4M3, z scaled back by the row scale,
    h = bf16(bf16(relu(z)^2) * up_s^2) per program half / E4M3 with a per-row scale, the halves' down outputs scaled
    back and summed (E4M3 values <= 240 round alike in float8_e4m3fn and trn2's float8_e4m3)."""
    T, Hd = x.shape
    q8 = lambda t: t.to(torch.float8_e4m3fn).float()  # noqa: E731
    sx = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-30) / 240.0
    x8 = q8((x.float() * (1.0 / sx)).to(torch.bfloat16).float())
    out = torch.zeros(T, Hd)
    for slot, e in enumerate(local.tolist()):
        t, k = torch.nonzero(ids == e, as_tuple=True)
        if len(t) == 0:
            continue
        z = (x8 @ up[slot].float()) * sx
        hb = (torch.relu(z) ** 2).to(torch.bfloat16).float()
        hT = (hb * up_s[slot] ** 2).to(torch.bfloat16).float()
        I = hT.shape[1]
        y = torch.zeros(T, Hd)
        for p in range(nprog):
            hp = hT[:, p * I // nprog:(p + 1) * I // nprog]
            if not quant_h:  # fp8_up: the down in bf16
                y += hp @ down[slot][p * I // nprog:(p + 1) * I // nprog].float()
                continue
            sh = hp.amax(-1, keepdim=True).clamp_min(1e-30) / 240.0
            y += (q8(hp * (1.0 / sh)) @ down[slot][p * I // nprog:(p + 1) * I // nprog].float()) * sh
        y = y * dn_s[slot]
        o = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-12) * nw[slot]).to(torch.bfloat16).float()
        o = o[t]
        out.index_add_(0, t, o * w[t, k].unsqueeze(1))
    return out


@pytest.mark.parametrize("T,seed", [(4, 21), (2, 22)])
def test_moe_ep_decode_fp8_act_sim(T, seed):
    """fp8_act: E4M3 activations + TensorE double_row on the long-run layouts; matches an emulation of its rounding
    points closely and the bf16 reference within E4M3's error."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 4096, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    ids[0, 0], ids[-1, 1] = 6, 13
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True,
        up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, fp8_act=True, dpf=T == 4)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    emu = routed_ref_fp8act(x, ids, w, local, up, up_s, down, dn_s, nw)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    e_emu = ((got - emu).norm() / emu.norm()).item()
    e_ref = ((got - ref).norm() / ref.norm()).item()
    assert e_emu < 1e-2 and 3e-3 < e_ref < 6e-2, (e_emu, e_ref)


@pytest.mark.parametrize("T,seed", [(4, 31), (8, 32), (1, 33)])
def test_moe_ep_decode_wide_finish_sim(T, seed):
    """The wide epilogue (wide_fin: RC <= 64 route rows spread over nc partitions each) == the plain one and the
    reference, on the long-run layouts at C1-like T."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 4096, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    ids[0, 0] = 6
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    outs = []
    for wf in (False, True):
        out = nki.simulate(nki.jit(moe_ep_decode))[2](
            bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
            tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
            tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True,
            up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, wide_fin=wf, dq=T % 2, dpf=T != 8)
        out = out[0] if isinstance(out, (tuple, list)) else out  # (wide: the planes are returned too)
        outs.append(torch.from_numpy(np.asarray(_first(out), dtype=np.float32)))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    for o in outs:
        assert ((o - ref).norm() / ref.norm()).item() < 5e-3
    assert ((outs[1] - outs[0]).norm() / outs[0].norm()).item() < 1e-5


@pytest.mark.parametrize("T,seed,priv,ct", [(4, 41, False, 1), (8, 42, False, 1), (4, 43, True, 2), (8, 44, True, 1),
                                            (4, 45, True, 1)])
def test_moe_ep_decode_fused_router_sim(T, seed, priv, ct):
    """`moe_ep_decode_fused` (router + tables + EP decode in one kernel) == the router kernel followed by the EP
    kernel (and the CPU reference of its routing). priv (ERGO_MOE_FUSED_EP=2): per-program table sets, no table
    barriers, the router's x^T reused by the EP kernel; ct: column tiling (both sides)."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode, moe_ep_decode_fused
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router
    from merlin.serving.ergo.neuron.ops.moe_tables_nki import local_rep

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L = 4096, 2048, 64, 4
    x = (torch.randn(T, Hd, generator=g) * 0.5).to(torch.bfloat16)
    gate = (torch.randn(Hd, E, generator=g) * 0.05).to(torch.bfloat16)
    bias = torch.zeros(E)
    local = torch.tensor([4, 5, 6, 7])
    bias[4:6] = 5.0  # make this rank's experts busy
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    gb, br, lr_ = moe.router_gate_blocked(gate), moe.router_bias_rep(bias), local_rep(local)
    rm = torch.ones(T, 1)
    rm[-1] = 0.0
    RC = E_L * T
    kw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=ct)
    res = nki.simulate(nki.jit(moe_ep_decode_fused))[2](
        bf(x), bf(gb), br.numpy(), lr_.numpy(), rm.numpy(), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
        dn_s.numpy(), nw.numpy(), RC=RC, priv=priv, **kw)
    got = torch.from_numpy(np.asarray(res[0], dtype=np.float32))
    tabs = nki.simulate(nki.jit(ergo_router))[2](bf(x), bf(gb), br.numpy(), local_rep=lr_.numpy(), RC=RC,
                                                  rmask=rm.numpy())
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    ref = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(), *[np.asarray(t) for t in tabs],
        allrows=True, **kw)
    ref = torch.from_numpy(np.asarray(_first(ref), dtype=np.float32))
    assert ref.abs().sum() > 0
    assert torch.equal(got, ref), (got - ref).abs().max()


@pytest.mark.parametrize("T,ct,seed,cc", [(4, 4, 51, False), (8, 4, 52, False), (4, 2, 53, False), (4, 2, 54, True),
                                         (8, 4, 55, True)])
def test_moe_ep_decode_column_tiling_sim(T, ct, seed, cc):
    """ctile (TensorE column tiling for few tokens, nkilib mlp_tkg style): K blocks in parallel PE column quadrants,
    partial sums added at the PSUM evacuation; == the reference (and the untiled kernel up to fp32 order)."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 4096, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    ids[0, 0] = 6
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    outs = []
    for c_ in (1, ct):
        out = nki.simulate(nki.jit(moe_ep_decode))[2](
            bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
            tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
            tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True, x_pad=False,
            up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=c_, ctc=cc)
        outs.append(torch.from_numpy(np.asarray(_first(out), dtype=np.float32)))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    for o in outs:
        assert ((o - ref).norm() / ref.norm()).item() < 5e-3
    assert ((outs[1] - outs[0]).norm() / outs[0].norm()).item() < 2e-3


@pytest.mark.parametrize("T,ct,seed", [(4, 2, 61), (8, 1, 62)])
def test_moe_ep_decode_fp8_up_sim(T, ct, seed):
    """fp8_up: E4M3 x + double_row on the up projection only, bf16 (column-tiled) down: matches an emulation of its
    rounding points and the bf16 reference within the x quantization error."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I, E, E_L, k = 4096, 2048, 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([2, 6, 10, 13])
    ids[0, 0], ids[-1, 1] = 6, 13
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    tb = moe.ep_tables(ids, w, local, RC=min(128, E_L * T))
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True, x_pad=False,
        up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, fp8_up=True, ctile=ct)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    emu = routed_ref_fp8act(x, ids, w, local, up, up_s, down, dn_s, nw, quant_h=False)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    e_emu = ((got - emu).norm() / emu.norm()).item()
    e_ref = ((got - ref).norm() / ref.norm()).item()
    assert e_emu < 1e-2 and e_ref < 6e-2, (e_emu, e_ref)


@pytest.mark.parametrize("T,heavy,lr,seed", [(64, 1.0, 0, 81), (128, 1.0, 0, 82), (128, 0.5, 0, 83), (40, 0.0, 0, 84),
                                             (64, 1.0, 1, 85)])
def test_moe_ep_decode_multi_tile_sim(T, heavy, lr, seed):
    """RC > 128 (ERGO_MOE_DECODE_1PASS: up to 128 rows x 4 local routes in ONE weight pass): the multi-tile epilogue
    == the reference. heavy: the share of tokens routed to all 4 local experts (1.0: every 128-row tile full; 0.5 at
    T 128: tiles 0-1 full, 2 partial, 3 empty; 0.0: tiles past 0 empty, skipped at run time). lr: the EP layout's
    long-run / q-blocked kwargs with column tiling 2 (the served decode config)."""
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

    g = torch.Generator().manual_seed(seed)
    Hd, I = (4096, 2048) if lr else (2048, 512)
    E, E_L, k = 16, 4, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    local = torch.tensor([2, 6, 10, 13])
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    nh = int(round(heavy * T))
    for t in range(nh):
        ids[t] = local[torch.randperm(E_L, generator=g)]
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    RC = -(-E_L * T // 128) * 128
    assert RC > 128
    tb = moe.ep_tables(ids, w, local, RC=RC)
    n_routes = int((tb["row_tok"] < T).sum())
    assert (heavy == 1.0) <= (n_routes == E_L * T)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=bool(lr))
    kw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=2) if lr else {}
    out = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(),
        tb["row_tok"].numpy(), tb["row_w"].numpy(), tb["row_slot"].numpy(), allrows=True, x_pad=False, **kw)
    got = torch.from_numpy(np.asarray(_first(out), dtype=np.float32))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, (err, n_routes)
    none = ~(ids.unsqueeze(-1) == local.view(1, 1, -1)).any(-1).any(-1)
    assert torch.all(got[none] == 0)
