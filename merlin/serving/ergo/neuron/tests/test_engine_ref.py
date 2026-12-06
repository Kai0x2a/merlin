"""The engine layer loop over paged KV (ErgoEngine + RefOps), driven by the service scheduler, against the reference
model's own greedy generation on a tiny synthetic checkpoint with Ergo's real structure (window 512, page 128): chunked
prefill, decode, two DP groups, prefix reuse with window pages, host-tier spill / fill."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.reference.synthetic import write_checkpoint

    cfg = tiny_config(local_attention_window=512, num_hidden_layers=8)
    return write_checkpoint(tmp_path_factory.mktemp("tiny"), cfg, seed=0)


def _drive(sched, runner):
    outs = {}
    while True:
        b = sched.schedule()
        if b is None:
            assert not sched.waiting
            return outs
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)


def test_engine_matches_reference(ckpt):
    from merlin.serving.ergo.neuron.engine import layout as LY
    from merlin.serving.ergo.neuron.engine.runner import RefRunner
    from merlin.serving.ergo.reference.model import ErgoReference
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler

    prof = replace(S.PROFILES["REF_TINY"], global_pages=48, local_pages=64, host_pages=64, prefill_chunk=384,
                   max_seqs=3)
    runner = RefRunner(str(ckpt), LY.PRESETS["stub4"], prof.global_pages, prof.local_pages, prof.max_seqs)
    sched = Scheduler(prof, runner.groups)
    ref = ErgoReference(str(ckpt))
    rng = random.Random(0)
    V = ref.cfg.vocab_size
    base = [rng.randrange(3, V) for _ in range(900)]
    prompts = [base + [rng.randrange(3, V) for _ in range(40 + 7 * i)] for i in range(3)]  # shared 900-token prefix
    prompts.append([rng.randrange(3, V) for _ in range(700)])
    want = [ref.generate([p], 6, stop_on_eos=False)[0]["output_ids"] for p in prompts]
    rid = 0
    for wave in (prompts[:2], prompts[2:]):  # the second wave reuses the first wave's cached prefix
        for p in wave:
            sched.add(rid, p, 6, ignore_eos=True)
            rid += 1
        outs = _drive(sched, runner)
        for r, toks in outs.items():
            assert toks == want[r], r
    kv = sched.state()["kv"]
    assert sum(k["hits"] for k in kv) >= 1, kv


def test_engine_host_tier_roundtrip(ckpt):
    """Pools too small to keep every prefix on device: evicted prefixes are spilled to the host store and filled back;
    the reused KV must still give the reference's tokens."""
    from merlin.serving.ergo.neuron.engine import layout as LY
    from merlin.serving.ergo.neuron.engine.runner import RefRunner
    from merlin.serving.ergo.reference.model import ErgoReference
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler

    prof = replace(S.PROFILES["REF_TINY"], global_pages=12, local_pages=48, host_pages=200, prefill_chunk=512,
                   max_seqs=1)
    lay = replace(LY.PRESETS["stub4"], attn_tp=4, attn_dp=1)
    runner = RefRunner(str(ckpt), lay, prof.global_pages, prof.local_pages, prof.max_seqs)
    sched = Scheduler(prof, runner.groups)
    ref = ErgoReference(str(ckpt))
    rng = random.Random(1)
    V = ref.cfg.vocab_size
    sessions = [[rng.randrange(3, V) for _ in range(800)] for _ in range(3)]
    rid = 0
    for turn in range(2):
        for i in range(3):
            p = sessions[i]
            sched.add(rid, p, 3, ignore_eos=True)
            got = _drive(sched, runner)[rid]
            assert got == ref.generate([p], 3, stop_on_eos=False)[0]["output_ids"], (turn, i)
            sessions[i] = p + got + [rng.randrange(3, V) for _ in range(60)]
            rid += 1
    kv = sched.state()["kv"][0]
    assert kv["spills"] > 0 and kv["fills"] > 0 and kv["hits"] >= 3, kv
