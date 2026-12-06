"""`moe_prefill_nki.moe_ep_prefill` (NKI simulator, LNC2) + `moe.ep_prefill_tables` against the fp32 emulation."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe, moe_layout  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import routed_ref  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2  # noqa: E402

bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731


@pytest.mark.parametrize("T,seed,qb,Hd", [(150, 0, False, 2048), (40, 1, False, 2048), (40, 2, True, 4096)])
def test_moe_ep_prefill_sim(T, seed, qb, Hd):
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

    g = torch.Generator().manual_seed(seed)
    I, E, E_L, k = 512, 8, 3, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([1, 4, 6])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    W = 8
    tb = moe.ep_prefill_tables(ids, w, local, W)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=qb)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                  dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(), dn_qb=qb)
    o = torch.from_numpy(np.asarray(o).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    got = moe.ep_prefill_combine_ref(o.reshape(W * 128, Hd), tb["slot_tok"], tb["slot_w"], T)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


@pytest.mark.parametrize("skewed", [False, True])
def test_prefill_option_a_end_to_end_sim(skewed):
    """world 4 EP ranks (2 experts each): each runs moe_ep_prefill into its all-to-all send buffer, the all-to-all is
    emulated (block transpose), each owner runs route_owner_sum_gather; the owners' rows == the routed reference.
    skewed: every token routes to the same experts (the engine warm-up's repeated token, j165): several items per
    expert and a hot (src, dst) pair beyond the average capacity; W / C from `moe_device.prefill_capacity`."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.ops.moe_combine_nki import route_owner_sum_gather
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

    g = torch.Generator().manual_seed(5)
    T, Hd, I, E, k, world = (300 if skewed else 60), 2048, 256, 8, 4, 4
    E_L = E // world
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    if skewed:
        ids[:] = torch.tensor([0, 1, 2, 5])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E, Hd, I), rand_fp8(g, E, I, Hd)
    up_s, dn_s = rand_pow2(g, E, I, lo=-12, hi=-8), rand_pow2(g, E, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E, Hd, generator=g)
    owner = torch.arange(T) % world
    W, C = MD.prefill_capacity(ids, owner, E_L, world, -(-T // world))
    if not skewed:
        assert (W, C) == (E_L + -(-T * min(k, E_L) // 128) + 1, 64)
    else:
        assert C > 64  # the hot pair (rank 0 -> each owner: 75 tokens x 2 local experts) exceeds the average size
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    sends, tabs = [], []
    for r in range(world):
        loc = torch.arange(r * E_L, (r + 1) * E_L)
        tb = moe.ep_prefill_tables(ids, w, loc, W)
        own = torch.nonzero(owner == r).view(-1)
        a2 = moe.prefill_a2a_tables(ids, w, owner, r, E_L, world, C, tb["item_e"], tb["slot_tok"], loc, own)
        assert not bool(a2["overflow"])
        ka = moe_layout.kernel_args(up[loc], up_s[loc], down[loc], dn_s[loc], nprog=2)
        o = nki.simulate(nki.jit(moe_ep_prefill))[2](
            bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s[loc].numpy(), nw[loc].numpy(),
            tb["item_e"].numpy(), tb["item_src"].numpy(), tb["n_items"].numpy(), a2["slot_dst"].numpy(),
            send_rows=world * C)
        sends.append(np.asarray(o)[:world * C].reshape(world, C, Hd))
        tabs.append((own, a2))
    ref = routed_ref(x, ids, w, torch.arange(E), up, up_s, down, dn_s, nw)
    for r in range(world):
        recv = np.concatenate([sends[j][r] for j in range(world)])  # block j = from rank j
        own, a2 = tabs[r]
        out = nki.simulate(nki.jit(route_owner_sum_gather))[2](recv, a2["gidx"].numpy(), a2["w_own"].numpy())
        got = torch.from_numpy(np.asarray(out, dtype=np.float32))
        err = ((got - ref[own]).norm() / ref[own].norm()).item()
        assert err < 5e-3, (r, err)


@pytest.mark.parametrize("skewed,pb,xe", [(False, False, False), (True, False, False), (True, True, False),
                                         (False, False, True), (True, True, True)])
def test_moe_ep_prefill_dense_sim(skewed, pb, xe):
    """Dense combine mode: weighted route rows added into per-program fp32 planes (DMA RMW scatter); the sum of the
    planes == the routed reference of this rank's experts for every token."""
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

    g = torch.Generator().manual_seed(9)
    T, Hd, I, E, E_L, k = 150, 2048, 256, 8, 3, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    if skewed:
        ids[:] = torch.tensor([1, 4, 6, 0])  # every token hits all 3 local experts: 2 items each, same rows
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([1, 4, 6])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    W = E_L + -(-T * E_L // 128)
    tb = moe.ep_prefill_tables(ids, w, local, W)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x if xe else xa), f8(ka["up"]), ka["up_s2t"].numpy(),
                                                  f8(ka["down"]), dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                  slot_w=tb["slot_w"].view(W, 128).numpy(), planes_bf16=pb,
                                                  x_exact=xe)
    o = np.asarray(o)
    if pb:
        o = torch.from_numpy(o.view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16).float()
    else:
        o = torch.from_numpy(o.astype(np.float32))
    o = o.view(2, T + 1, Hd)
    got = o[:, :T].sum(0)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


def _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det, pb=True, nz=False, xpf=False):
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    T, Hd = x.shape
    tb = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=det, nozero=nz)
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                  dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                  slot_w=tb["slot_w"].numpy(), planes_bf16=pb, x_exact=True,
                                                  xpf=xpf,
                                                  **(dict(slot_first=tb["slot_first"].numpy()) if nz else {}))
    o = np.asarray(o)
    if pb:
        o = torch.from_numpy(o.view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16).float()
    else:
        o = torch.from_numpy(o.astype(np.float32))
    o = o.view(2, T + 1, Hd)
    if nz:
        tch = tb["touched"]
        z = torch.zeros(T, Hd)
        return torch.where(tch[:, 0:1] > 0, o[0, :T], z) + torch.where(tch[:, 1:2] > 0, o[1, :T], z), tb
    return o[0, :T] + o[1, :T], tb


@pytest.mark.parametrize("E_L,nz,xpf", [(4, False, False), (3, False, False), (4, True, False), (4, True, True),
                                        (3, False, True)])
def test_prefill_det_tables_batch_independent_sim(E_L, nz, xpf):
    """det tables (expert e -> LNC program e % 2, expert order, equal padded trip counts): a token's routed output
    with bf16 planes is BITWISE the same whatever else is in the batch (j326), and matches the reference."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    g = torch.Generator().manual_seed(17)
    Hd, I, E, k = 2048, 256, 16, 4
    local = torch.tensor([1, 4, 6, 7][:E_L])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    x0 = torch.randn(40, Hd, generator=g).to(torch.bfloat16)
    ids0 = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(40)])
    ids0[:, :2] = torch.tensor([1, 4])           # the probe rows hit two local experts (one per program parity)
    ids0[:20, 2] = 6                             # half of them a third, same parity as expert 1 (write, then add)
    w0 = (torch.rand(40, k, generator=g) + 0.2).to(torch.bfloat16).float()
    outs = []
    # batch A: expert 4 (slot 1) gets < 128 rows -> the probe rows' two routes sit in items of different parity (two
    # program planes); batch B: every other row also routes to expert 4 (129..256 rows, 2 items) -> with the default
    # interleave both routes land in the SAME program plane (bf16 add order differs); det must not care
    others = [e for e in range(E) if e != 4]
    for T, skew in ((150, False), (200, True)):
        xr = torch.randn(T - 40, Hd, generator=g).to(torch.bfloat16)
        if skew:
            idr = torch.stack([torch.cat([torch.tensor([4]), torch.tensor(others)[torch.randperm(E - 1,
                                                                                              generator=g)[:k - 1]]])
                               for _ in range(T - 40)])
        else:
            idr = torch.stack([torch.tensor(others)[torch.randperm(E - 1, generator=g)[:k]] for _ in range(T - 40)])
        wr = (torch.rand(T - 40, k, generator=g) + 0.2).to(torch.bfloat16).float()
        x, ids, w = torch.cat([xr, x0]), torch.cat([idr, ids0]), torch.cat([wr, w0])  # probe rows LAST
        W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
        W += 2 if xpf else 0  # (moe_kl adds them under ERGO_MOE_PREFILL_XPF)
        got, tb = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True, nz=nz, xpf=xpf)
        n = tb["n_items"]
        assert int(n[0]) == int(n[1])
        ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
        assert ((got - ref).norm() / ref.norm()).item() < 1e-2
        outs.append(got[-40:])
    assert torch.equal(outs[0], outs[1])


def test_prefill_fp8_x_sim():
    """x_scale: E4M3 token rows (per-row scale) + double_row up projection; matches the bf16 kernel on the
    dequantized rows closely, and the bf16 kernel on the original rows within the E4M3 error."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    g = torch.Generator().manual_seed(23)
    T, Hd, I, E, E_L, k = 200, 2048, 256, 16, 4, 4
    local = torch.tensor([1, 4, 6, 7])
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    tb = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)
    sx = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-30) / 240.0
    x8 = (x.float() / sx).to(torch.float8_e4m3fn)
    xdq = (x8.float() * sx).to(torch.bfloat16)

    def run(xin, **kw):
        o = nki.simulate(nki.jit(moe_ep_prefill))[2](xin, f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                      dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                      tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                      slot_w=tb["slot_w"].numpy(), x_exact=True, **kw)
        o = torch.from_numpy(np.asarray(o).astype(np.float32)).view(2, T + 1, Hd)
        return o[0, :T] + o[1, :T]
    got = run(f8(x8), x_scale=sx.numpy())
    emu = run(bf(xdq))
    ref = run(bf(x))
    e_emu = ((got - emu).norm() / emu.norm()).item()
    e_ref = ((got - ref).norm() / ref.norm()).item()
    assert e_emu < 1e-2 and 3e-3 < e_ref < 6e-2, (e_emu, e_ref)
