"""The per-rank paged attention reference (`ops/attn_ref.py`) against the unsharded transformers-`modeling_ergo`
form: weight permutation + TP sharding + paged / ring KV bookkeeping reproduce HF attention (CPU, fp32)."""

import pytest
import torch

from merlin.serving.ergo.neuron.ops import attn_ref as R


@pytest.fixture(scope="module")
def weights():
    return R.random_layer_weights(seed=1)


def _hf_prefill_then_decode(weights, x_pre, x_dec, local):
    """HF form: prefill x_pre at positions 0.., then decode x_dec tokens one by one; returns outputs [N, H]."""
    wqkv, wo, qn, kn = weights
    T = x_pre.shape[0]
    o_pre, k, v = R.full_attention_hf(x_pre, wqkv, wo, qn, kn, torch.arange(T), local)
    outs = [o_pre]
    for i in range(x_dec.shape[0]):
        p = T + i
        o, k1, v1 = R.full_attention_hf(x_dec[i:i + 1], wqkv, wo, qn, kn, torch.tensor([p]), local,
                                        k.to(torch.bfloat16), v.to(torch.bfloat16), torch.arange(p))
        k, v = torch.cat([k, k1]), torch.cat([v, v1])
        outs.append(o)
    return torch.cat(outs)


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("tp", [8, 16])
def test_sharded_paged_matches_hf(weights, local, tp):
    torch.manual_seed(0)
    T, ND = 700, 3  # prefill crosses the window and 5+ pages; decode crosses a page boundary at 768? (700..702)
    x_pre = torch.randn(T, R.H).to(torch.bfloat16)
    x_dec = torch.randn(ND, R.H).to(torch.bfloat16)
    want = _hf_prefill_then_decode(weights, x_pre, x_dec, local)
    got = torch.zeros_like(want)
    n_pages = 8
    for rank in range(tp):
        W = R.shard_weights(*weights, tp, rank)
        Kp = torch.zeros(16, R.PAGE, R.D, dtype=torch.bfloat16)
        Vp = torch.zeros_like(Kp)
        # page ids deliberately scrambled
        table = torch.tensor([9, 3, 14, 0, 7, 11, 2, 5][: (R.RING if local else n_pages)], dtype=torch.int32)
        # chunked prefill: 3 chunks of uneven size
        o, s = [], 0
        for n in (256, 300, 144):
            o.append(R.prefill_chunk(x_pre[s:s + n], W, Kp, Vp, table, s, local))
            s += n
        o.append(R.decode_step(x_dec[0:1], W, Kp, Vp, table[None], torch.tensor([T]), local))
        for i in range(1, ND):
            o.append(R.decode_step(x_dec[i:i + 1], W, Kp, Vp, table[None], torch.tensor([T + i]), local))
        got += torch.cat(o)
    err = ((got - want).norm() / want.norm()).item()
    assert err < 2e-2, err


def test_global_layers():
    assert R.GLOBAL_LAYERS == list(range(3, 64, 4)) and len(R.LOCAL_LAYERS) == 48


def test_ring_window_pages():
    ring = torch.tensor([10, 11, 12, 13, 14])
    for p in (0, 300, 510, 511, 512, 639, 640, 767, 768, 5000):
        pages, k0 = R.ring_window_pages(ring, p)
        # every position of the window [p-511, p] is in the positional window [128 k0, 128 k0 + 640)
        lo = max(0, p - 511)
        assert 128 * k0 <= lo and p < 128 * k0 + R.RING * R.PAGE - 1
        for t in (lo, p):
            j = t // 128
            assert pages[j - k0] == ring[j % R.RING]
