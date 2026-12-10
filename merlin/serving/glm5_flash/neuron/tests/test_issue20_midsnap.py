"""Issue 20 (opt-in, EngineConfig.kda_midsnap): a KDA snapshot inside a prefill chunk without splitting it, under the
NKI CPU simulator. `kda.kda_prefill(..., snap=s)` must leave the chunk's outputs bitwise unchanged and return as its
snapshot bitwise the (conv, ssm) state a step that ends after s tokens leaves (the split-step reference), at every
position kind: the first / a middle / the last 64-token chunk, none (0: zeros), and across "blk" token blocks."""

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import synthetic_shard  # noqa: E402

Hl = 8


def _bits(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _case(T, seed=7):
    w = synthetic_shard(Hl, seed=5, saturate=False)
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(T, 4096, generator=g)
    x = (emb * torch.rsqrt(emb.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    conv0 = (torch.randn(3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm0 = torch.randn(Hl, 128, 128, generator=g) * 0.05
    return w, x, conv0, ssm0


def _i(n):
    return torch.tensor(n, dtype=torch.int32)


class _RowF:
    """torch.nn.functional with a row-by-row `linear`: CPU bf16 GEMMs are not row-invariant across M (a row of a
    256-row product differs from the same row of a 64-row one in the last bit), so the split-step reference would
    differ in its in-projection, not in the snapshot; one row at a time makes every row's product the same."""

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    @staticmethod
    def linear(x, wt, b=None):
        rows = [torch.nn.functional.linear(x[i:i + 1], wt, b) for i in range(x.shape[0])]
        return torch.cat(rows, 0) if rows else torch.nn.functional.linear(x, wt, b)


@pytest.fixture(scope="module", autouse=True)
def _row_linear():
    mp = pytest.MonkeyPatch()
    mp.setattr(K, "F", _RowF())
    yield
    mp.undo()


@pytest.fixture(scope="module", params=sorted(K.SNAP_KERNELS))
def served(request):
    """Every served-kernel choice (kda.PREFILL_KERNEL) with its _snap form: the plain path and the snapshot path run
    the same math (issue 20 follows PR #121's revert to kda_prefill_tkg2)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(K, "_PREFILL_K", K._make_prefill_kernel(request.param))
    mp.setattr(K, "_PREFILL_K_SNAP", K._make_prefill_kernel(K.SNAP_KERNELS[request.param]))
    yield request.param
    mp.undo()


def test_served_kernel_has_a_snap_form():
    assert K.PREFILL_KERNEL in K.SNAP_KERNELS and K.PREFILL_SNAP_KERNEL == K.SNAP_KERNELS[K.PREFILL_KERNEL]
    from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KP
    assert all(hasattr(KP, a) and hasattr(KP, b) for a, b in K.SNAP_KERNELS.items())


@pytest.fixture(scope="module")
def base256(_row_linear, served):
    w, x, conv0, ssm0 = _case(256)
    return (w, x, conv0, ssm0), K.kda_prefill(x, w, conv0, ssm0, _i(256))


@pytest.mark.parametrize("s", [64, 128, 192])
def test_snapshot_equals_split_step(base256, s):
    (w, x, conv0, ssm0), (o0, c0, s0) = base256
    o, c, S, (cm, sm) = K.kda_prefill(x, w, conv0, ssm0, _i(256), snap=_i(s))
    assert _bits(o, o0) and _bits(c, c0) and _bits(S, s0)  # the chunk itself is unchanged
    _, c1, s1 = K.kda_prefill(x[:s], w, conv0, ssm0, _i(s))  # the split-step reference
    assert _bits(cm, c1) and _bits(sm, s1)
    o2, c2, s2 = K.kda_prefill(x[s:], w, c1, s1, _i(256 - s))  # resuming from the snapshot ends where the chunk does
    assert _bits(c2, c0) and _bits(s2, s0)
    assert torch.equal(o2, o0[s:])


def test_no_snapshot_is_zeros(base256):
    (w, x, conv0, ssm0), (o0, c0, s0) = base256
    o, c, S, (cm, sm) = K.kda_prefill(x, w, conv0, ssm0, _i(256), snap=_i(0))
    assert _bits(o, o0) and _bits(c, c0) and _bits(S, s0)
    assert not cm.any() and not sm.any()


def test_partial_chunk(base256):
    """A short last chunk (n_valid < T): the snapshot inside its valid rows is the split step's state."""
    (w, x, conv0, ssm0), _ = base256
    o0, c0, s0 = K.kda_prefill(x, w, conv0, ssm0, _i(200))
    o, c, S, (cm, sm) = K.kda_prefill(x, w, conv0, ssm0, _i(200), snap=_i(128))
    assert _bits(o, o0) and _bits(c, c0) and _bits(S, s0)
    _, c1, s1 = K.kda_prefill(x[:128], w, conv0, ssm0, _i(128))
    assert _bits(cm, c1) and _bits(sm, s1)


@pytest.mark.parametrize("s", [64, 128, 192])
def test_across_token_blocks(monkeypatch, base256, s):
    """"blk" token blocks of 128 rows (BLOCK_HT shrunk): the block holding the snapshot emits it, at a block's end
    (128) or inside the second block (192), and the outputs equal the plain blocked call."""
    (w, x, conv0, ssm0), _ = base256
    monkeypatch.setattr(K, "BLOCK_HT", 128 * Hl)
    o0, c0, s0 = K.kda_prefill(x, w, conv0, ssm0, _i(256))
    o, c, S, (cm, sm) = K.kda_prefill(x, w, conv0, ssm0, _i(256), snap=_i(s))
    assert _bits(o, o0) and _bits(c, c0) and _bits(S, s0)
    _, c1, s1 = K.kda_prefill(x[:s], w, conv0, ssm0, _i(s))
    assert _bits(cm, c1) and _bits(sm, s1)


def test_snap_needs_the_nki_kernel(base256):
    (w, x, conv0, ssm0), _ = base256
    with pytest.raises(ValueError):
        K.kda_prefill(x, w, conv0, ssm0, _i(256), impl="torch", snap=_i(64))
