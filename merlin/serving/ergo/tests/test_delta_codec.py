"""Delta StepBatch codec (batch.DeltaCodec): rank 0's encode + a peer's decode rebuild every StepBatch of a scheduler
run exactly (prefix-cache hits, host tier, SP prefill over the DP groups, cancellations), with far fewer bytes."""
import pickle
import random
from dataclasses import replace

from merlin.serving.ergo.neuron.engine.batch import DeltaCodec
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import Scheduler


def _run(cp: int, sp: bool):
    prof = replace(S.PROFILES["STUB"], global_pages=64, local_pages=48, max_seqs=3, prefill_chunk=512, max_decode_rows=4,
                   max_context=16384, host_pages=64, sp_prefill=sp)
    sched = Scheduler(prof, 4, cp=cp)
    rng = random.Random(3)
    base = [rng.randrange(3, 900) for _ in range(3000)]
    for rid in range(6):
        sched.add(rid, (base if rid % 2 else [rng.randrange(3, 900) for _ in range(800 * (rid + 1))]) +
                  [rid] * 50, 40, ignore_eos=True)
    enc, dec = DeltaCodec(), DeltaCodec()
    full_bytes = delta_bytes = n = 0
    while (b := sched.schedule()) is not None:
        n += 1
        m = enc.encode(b)
        out = dec.decode(pickle.loads(pickle.dumps(m)))
        assert out == b, (b.step, b, out)
        full_bytes += len(pickle.dumps(b))
        delta_bytes += len(pickle.dumps(m))
        if n == 40:
            sched.cancel(3)
        sched.complete(b, {s.rid: 7 for s in b.seqs if s.sample})
    return n, full_bytes, delta_bytes


def test_delta_roundtrip_cp_sp():
    n, fb, db = _run(cp=4, sp=True)
    assert n > 50 and db < fb, (n, fb, db)


def test_delta_roundtrip_plain():
    n, fb, db = _run(cp=1, sp=False)
    assert n > 50 and db < fb, (n, fb, db)


def test_delta_step_gap_raises():
    import pytest
    from merlin.serving.ergo.neuron.engine.batch import SeqRows, StepBatch
    enc, dec = DeltaCodec(), DeltaCodec()
    b1 = StepBatch(1, "decode", [SeqRows(1, 0, 5, [3], [0], 0, [1], True)], [[]])
    b2 = StepBatch(2, "decode", [SeqRows(1, 0, 6, [3], [0], 0, [1], True)], [[]])
    enc.encode(b1)
    with pytest.raises(RuntimeError):
        dec.decode(enc.encode(b2))


def test_delta_roundtrip_dspark_spec():
    """dspark (ergo/dspark): StepBatch.spec (verify blocks and tracked plain steps) round-trips every step (a regular
    field: the codec's generic extra-field path)."""
    from merlin.serving.ergo.dspark.sched import DSparkScheduler
    from merlin.serving.ergo.dspark.stub import SpecStubRunner
    prof = replace(S.PROFILES["STUB"], global_pages=64, local_pages=48, max_seqs=3, prefill_chunk=512, max_decode_rows=4,
                   max_context=16384, host_pages=64, sp_prefill=True, dspark_n=3)
    run = SpecStubRunner(4, 64, 48, 3)
    sched = DSparkScheduler(prof, 4, 64, 48, max_seqs=3, cp=4)
    rng = random.Random(9)
    sched.add(0, [rng.randrange(1000, 9000) for _ in range(1300)], 40, ignore_eos=True)
    enc, dec = DeltaCodec(), DeltaCodec()
    kinds = set()
    while (b := sched.schedule()) is not None:
        m = dec.decode(pickle.loads(pickle.dumps(enc.encode(b))))
        assert m == b and m.spec == b.spec, (b.step, b.spec, m.spec)
        kinds.add("verify" if b.spec and next(iter(b.spec.values()))["drafts"] is not None else
                  ("tracked" if b.spec else "plain"))
        if b.step == 3:
            sched.add(1, [rng.randrange(1000, 9000) for _ in range(200)], 5, ignore_eos=True)
        sched.complete(b, run.step(b))
    assert kinds >= {"verify", "tracked"}, kinds
