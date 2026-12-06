"""End to end on a tiny random-weight Ergo written in the real checkpoint format (MXFP4 experts)."""

import pytest
import torch

from merlin.serving.ergo.reference.config import ErgoConfig, tiny_config
from merlin.serving.ergo.reference.model import ErgoReference
from merlin.serving.ergo.reference.synthetic import write_checkpoint

from .naive import Naive


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = write_checkpoint(tmp_path_factory.mktemp("tiny"), tiny_config(), seed=0)
    return d, ErgoConfig.from_model_dir(d)


def _ids(n, seed=0, vocab=512):
    return torch.randint(0, vocab, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_config_layer_kinds(tiny):
    _, cfg = tiny
    assert cfg.global_layers == [3, 7]
    real = ErgoConfig()
    assert real.global_layers == list(range(3, 64, 4)) and len(real.global_layers) == 16
    assert not real.is_moe(0) and real.is_moe(1) and real.is_moe(63)


def test_matches_naive_transcription(tiny):
    d, cfg = tiny
    ids = _ids(40)  # > 2 windows of 16
    ref = ErgoReference(d, cfg)
    got = ref.forward([(ids, ref.new_state())], rows=["all"])[0]
    want = Naive(d, cfg).logits(ids)
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)
    assert ref.stats["experts_dequantized"] > 0


def test_incremental_equals_one_shot_and_batching(tiny):
    d, cfg = tiny
    ref = ErgoReference(d, cfg)
    a, b = _ids(37, 1), _ids(23, 2)
    full_a = ref.forward([(a, ref.new_state())], rows=["all"])[0]
    # chunked prefill (crossing the window) + single-token decode
    st = ref.new_state()
    parts = [ref.forward([(a[:5], st)], rows=["all"])[0], ref.forward([(a[5:21], st)], rows=["all"])[0]]
    for t in a[21:]:
        parts.append(ref.forward([([t], st)])[0])
    torch.testing.assert_close(torch.cat(parts), full_a, rtol=1e-4, atol=1e-4)
    # two sequences in one batch == separately
    sa, sb = ref.new_state(), ref.new_state()
    la, lb = ref.forward([(a, sa), (b, sb)], rows=["all", "all"])
    torch.testing.assert_close(la, full_a, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lb, ref.forward([(b, ref.new_state())], rows=["all"])[0], rtol=1e-4, atol=1e-4)
    assert st.length == 37 and st.k[3].shape[0] == 37 and st.k[0].shape[0] == cfg.local_attention_window - 1


def test_generate_and_teacher_force_agree(tiny):
    d, cfg = tiny
    ref = ErgoReference(d, cfg)
    prompts = [_ids(9, 3), _ids(30, 4)]
    res = ref.generate(prompts, max_new=12, stop_on_eos=False, keep_prefill_states=True)
    for p, r in zip(prompts, res):
        assert len(r["output_ids"]) == 12
        tf = ref.teacher_force(p, r["output_ids"])
        assert tf["argmax"] == r["output_ids"]
        torch.testing.assert_close(torch.tensor(tf["margins"]), torch.tensor(r["margins"]), rtol=1e-3, atol=1e-3)
        tf2 = ref.teacher_force_after(r["prefill_state"], r["prefill_logits"], r["output_ids"])
        assert tf2["argmax"] == r["output_ids"]


def test_bf16_activation_mode_is_close(tiny):
    d, cfg = tiny
    ids = _ids(20, 5)
    a = ErgoReference(d, cfg).forward([(ids, ErgoReference(d, cfg).new_state())], rows=["all"])[0]
    b = ErgoReference(d, cfg, act_bf16=True).forward([(ids, ErgoReference(d, cfg).new_state())], rows=["all"])[0]
    assert not torch.equal(a, b)
    assert (a - b).abs().mean() < 0.1 * a.abs().mean()  # random tiny nets amplify rounding (~4 %)


def test_mxfp4_c_and_torch_paths_agree(tiny, monkeypatch):
    d, cfg = tiny
    ids = _ids(12, 6)
    a = ErgoReference(d, cfg).forward([(ids, ErgoReference(d, cfg).new_state())])[0]
    import merlin.serving.ergo.reference.mxfp4 as m
    monkeypatch.setattr(m, "_load_lib", lambda: None)
    b = ErgoReference(d, cfg).forward([(ids, ErgoReference(d, cfg).new_state())])[0]
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)   # fused small-row GEMM sums in another order


def test_untagged_rounding_call_still_supported(tiny):
    d, cfg = tiny
    m = ErgoReference(d, cfg, act_bf16=True)
    x = torch.tensor([1.0 + 2 ** -12])
    assert m._r(x).item() == 1.0 and m._r("qk", x).item() == 1.0
    assert ErgoReference(d, cfg)._r(x).item() == x.item()
