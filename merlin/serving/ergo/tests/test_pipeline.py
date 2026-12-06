"""Step pipelining, scheduler / runner side (INTERFACES "Step pipelining"; ERGO_PIPELINE=1): the worker's StepLoop
launches step N + 1 (`Scheduler.schedule_ahead`, decode rows fed [FEED]) before it reads step N's tokens. Against the
CPU stub, whose pipelined steps run lazily in launch order (a device queue), the outputs must equal the serial loop's
(and the stub model's reference) with EOS, cancellation, max_tokens cuts and admissions in the middle, and no page may
go back to the pool while a launched step still holds its request."""

from __future__ import annotations

import pickle
import random
from dataclasses import replace

from merlin.serving.ergo.neuron.engine.batch import FEED, DeltaCodec
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import Scheduler
from merlin.serving.ergo.service.steploop import StepLoop
from merlin.serving.ergo.service.stub import ErgoStubRunner, expected


def mk(prof: S.Profile, groups: int = 2):
    sched = Scheduler(prof, groups)
    runner = ErgoStubRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs)
    runner.prefill_s = runner.decode_s = 0.0
    return sched, runner


def drive(sched, runner, pipelined: bool, hooks=None, max_ticks: int = 100000) -> dict:
    loop = StepLoop(runner, pipelined)
    outs: dict[int, list] = {}
    fins: dict[int, str] = {}
    for t in range(max_ticks):
        if hooks and t in hooks:
            hooks[t](sched)
        if sched.idle() and not loop.busy() and (not hooks or t > max(hooks)):
            break
        for rid, tok, fin, _ in loop.tick(sched):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        for kv in sched.kv:
            kv.check()
    assert sched.idle() and not loop.busy()
    for kv in sched.kv:  # everything not cached went back to the pools
        assert kv.free_g() + len(kv.nodes) == kv.n_g
    return dict(outs=outs, fins=fins, stats=dict(sched.stats))


def prompts(n, seed=0, lo=1, hi=1500):
    rng = random.Random(seed)
    return [[rng.randrange(3, 30000) for _ in range(rng.randrange(lo, hi))] for _ in range(n)]


def test_pipelined_lone_request_matches_reference():
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512)
    sched, runner = mk(prof)
    p = prompts(1, seed=2, lo=700, hi=701)[0]
    sched.add(0, p, max_tokens=300, ignore_eos=True)
    res = drive(sched, runner, True)
    assert res["outs"][0] == expected(p, 300) and res["fins"][0] == "length"
    assert res["stats"]["ahead_steps"] >= 290, res["stats"]  # every decode step after the first is pipelined


def test_pipelined_equals_serial_with_admissions_and_rotation():
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512, max_decode_rows=2, max_seqs=3)
    ps = prompts(10, seed=4)
    runs = []
    for pipe in (False, True):
        sched, runner = mk(prof)
        hooks = {40 * i: (lambda s, i=i: s.add(i, ps[i], max_tokens=20 + 7 * i, ignore_eos=True)) for i in range(10)}
        runs.append(drive(sched, runner, pipe, hooks))
    assert runs[0]["outs"] == runs[1]["outs"] and runs[0]["fins"] == runs[1]["fins"]
    for i, p in enumerate(ps):
        assert runs[1]["outs"][i] == expected(p, 20 + 7 * i), i
    assert runs[1]["stats"].get("ahead_steps", 0) > 50, runs[1]["stats"]


def test_pipelined_eos_and_cancel_midrun():
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512, max_decode_rows=4)
    ps = prompts(4, seed=6, lo=200, hi=900)
    ref = [expected(p, 60) for p in ps]
    sched, runner = mk(prof)
    sched.eos = frozenset({ref[0][25], ref[2][41]})  # rid 0 stops at its token 26, rid 2 at 42 (unless earlier)
    for i, p in enumerate(ps):
        sched.add(i, p, max_tokens=60, ignore_eos=i == 3)
    res = drive(sched, runner, True, hooks={30: lambda s: s.cancel(1)})
    for i in (0, 2):
        k = next(j for j, t in enumerate(ref[i]) if t in sched.eos)
        assert res["outs"][i] == ref[i][:k + 1] and res["fins"][i] == "stop", i
    assert res["outs"][1] == ref[1][:len(res["outs"][1])] and 1 not in res["fins"]  # cancelled mid-decode
    assert res["outs"][3] == ref[3] and res["fins"][3] == "length"


def test_pages_held_until_the_last_launched_step_completes():
    """EOS at step N while N + 1 (its row fed [FEED]) is launched: the request's pages stay allocated until N + 1
    completes; its N + 1 token is dropped."""
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512)
    sched, runner = mk(prof, groups=1)
    p = prompts(1, seed=8, lo=300, hi=301)[0]
    ref = expected(p, 50)
    sched.eos = frozenset({ref[9]})
    sched.add(0, p, max_tokens=50)
    loop = StepLoop(runner, True)
    kv = sched.kv[0]
    emitted = []
    while not emitted or emitted[-1][2] is None:
        pend = loop.pending
        emitted += loop.tick(sched)
        if emitted and emitted[-1][2] == "stop":
            assert pend is not None and loop.pending is not None  # stopped at N, N + 1 in flight
            nb = loop.pending[0]
            assert nb.feed == pend[0].step and [s.tokens for s in nb.seqs] == [[FEED]]
            assert 0 in sched.reqs and kv.free_g() + len(kv.nodes) < kv.n_g  # still held
    assert [t for _, t, _, _ in emitted] == ref[:ref.index(ref[9]) + 1]
    assert loop.tick(sched) == []  # N + 1 completes: token dropped, pages released
    assert sched.idle() and not loop.busy() and kv.free_g() + len(kv.nodes) == kv.n_g


def test_ahead_declines_while_anything_else_is_due():
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512, max_decode_rows=1, max_seqs=2)
    sched, runner = mk(prof, groups=1)
    a, b = prompts(2, seed=9, lo=100, hi=200)
    sched.add(0, a, 40, True)
    loop = StepLoop(runner, True)
    while sched.reqs[0].prefilling or loop.pending is None or loop.pending[0].kind != "decode":
        loop.tick(sched)
    assert sched.schedule_ahead(loop.pending[0]) is not None  # lone decoder: pipelined
    sched.add(1, b, 40, True)  # an admission is possible -> drain
    assert sched.schedule_ahead(loop.pending[0]) is None


def test_feed_rides_the_delta_codec():
    from merlin.serving.ergo.neuron.engine.batch import SeqRows, StepBatch
    enc, dec = DeltaCodec(), DeltaCodec()
    b1 = StepBatch(1, "decode", [SeqRows(1, 0, 5, [3], [0], 0, [1], True)], [[]])
    b2 = StepBatch(2, "decode", [SeqRows(1, 0, 6, [FEED], [0], 0, [1], True)], [[]], feed=1)
    for b in (b1, b2):
        assert dec.decode(pickle.loads(pickle.dumps(enc.encode(b)))) == b
