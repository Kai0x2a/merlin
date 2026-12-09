"""Issue 14 (CPU, no Neuron SDK): the memoized admission (`PrefixCache(memo=True)`, the default) makes the same
decisions as the unmemoized one. Randomized multi-turn sessions with many requests waiting at once (sticky deep hits on a
full group, no room anywhere, host-tier spill / fill, cancels of waiting requests) are run by two schedulers, memo off
and on; every plan (kind, shape, ops), emitted token, admission, cache counter (but the memo's own) and the cache's
`tick` must be equal, and the memo must actually answer retries."""

from __future__ import annotations

import dataclasses
import random

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, STICKY, Decision, PrefixCache
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler
from merlin.serving.glm5_flash.service.stub import StubEngine

HPAGE, HSNAP = 1000, 100
MEMO_KEYS = ("waits_memo", "hash_memo")


def _text(rnd, n):
    return [1000 + rnd.randrange(140000) for _ in range(n)]


class Rig:
    """A prefix-reuse scheduler over the stub engine's device-state model (as test_prefix_cache.Rig), with a small row
    cap so that requests queue."""

    def __init__(self, memo, snaps=3, arena=64 * PAGE, host=0, rows=2):
        prof = S.PROFILES["AGENTX_C22"]
        e = dataclasses.replace(S.engine_config(prof=prof), mtp_k=prof.mtp_k, kda_snaps=snaps, arena_tokens=arena,
                                cmax=arena - 2 * PAGE)
        self.eng = StubEngine(e, 0, e.world, log=lambda *a: None)
        self.eng.step_s = {k: 0.0 for k in self.eng.step_s}
        self.sc = ReplicaScheduler(e, S.EOS_IDS, chunk=prof.chunk, max_rows=rows, warmed=S.warm_shapes(e),
                                   strict=True, spec={"mode": "real", "al": 3.0}, continuous=True,
                                   prefix={"snaps": snaps, "copy": True, "align": 64, "host_bytes": host,
                                           "page_bytes": HPAGE, "snap_bytes": HSNAP, "memo": memo},
                                   on_admit=self.eng.on_admit)
        self.trace: list = []
        self.out: dict[int, list] = {}

    def events(self, evs):
        self.sc.apply_events(evs)
        self.trace.append(("adm", tuple(self.sc.admit_log), len(self.sc.waiting)))
        self.sc.admit_log.clear()

    def step(self):
        plan = self.sc.plan()
        if plan is None:
            return False
        self.trace.append((plan.kind, plan.shape, repr(plan.ops)))
        if plan.ops:
            self.eng.run_ops(plan.ops)
        if plan.kind == "prefill":
            toks = self.sc.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
        else:
            toks = self.sc.apply_spec(plan, self.eng.spec_read(self.eng.spec_launch(plan)))
        for rid, t, _ in toks:
            self.out.setdefault(rid, []).append(t)
        self.trace.append(("adm", tuple(self.sc.admit_log), len(self.sc.waiting)))
        self.sc.admit_log.clear()
        self.sc.cache.check()
        return True


def _drive(memo, seed, host):
    """Bursts of session turns (deep reuses of the same few sessions: sticky waits) and fresh prompts, some waiting
    requests cancelled, steps in between; the same random script for memo off and on."""
    rnd = random.Random(seed)
    r = Rig(memo, host=host)
    sess: dict[int, list] = {}
    rid, live = 1, []
    for _ in range(30):
        evs = []
        for _ in range(rnd.randrange(1, 6)):
            k = rnd.randrange(5)
            prev = sess.get(k)
            if prev is None or rnd.random() < 0.1:
                p = [800000 + k] + _text(rnd, rnd.randrange(STICKY + 1000, 3 * STICKY))
            else:
                p = (prev + _text(rnd, rnd.randrange(64, 4000)))[:48000]
            sess[k] = p
            evs.append(("add", rid, p, rnd.randrange(1, 24), True, len(p) - rnd.randrange(0, 3), None))
            live.append(rid)
            rid += 1
        waiting = [s.rid for s in r.sc.waiting]
        if waiting and rnd.random() < 0.3:
            evs.append(("cancel", rnd.choice(waiting)))
        r.events(evs)
        for _ in range(rnd.randrange(0, 25)):
            if not r.step():
                break
    for _ in range(20000):
        if not r.step():
            break
    else:
        raise AssertionError("did not drain")
    return r


@pytest.mark.parametrize("seed,host", [(1, 0), (2, 0), (3, 40 * HPAGE), (4, 40 * HPAGE), (5, 10 ** 9)])
def test_memo_is_bit_identical(seed, host):
    a, b = _drive(False, seed, host), _drive(True, seed, host)
    assert a.trace == b.trace
    assert a.out == b.out
    ca, cb = a.sc.cache, b.sc.cache
    assert ca.tick == cb.tick and ca.next_eid == cb.next_eid and ca.next_hid == cb.next_hid
    sa = {k: v for k, v in ca.stats.items() if k not in MEMO_KEYS}
    sb = {k: v for k, v in cb.stats.items() if k not in MEMO_KEYS}
    assert sa == sb
    assert dataclasses.asdict(a.sc.stats) == dataclasses.asdict(b.sc.stats)
    assert ca.stats["waits_memo"] == 0 and ca.stats["hash_memo"] == 0
    assert sa["waits"] > 0 and cb.stats["waits_memo"] > 0, cb.stats  # the memo answered retries
    assert not cb._wmemo and not cb._hmemo  # nothing left behind once every request is placed or cancelled


def test_wait_verdict_reused_until_state_or_mask_changes():
    """Unit: a sticky wait is answered from the memo while the cache and the groups' mask are unchanged; a release
    (cache state) or a group's slot freeing (mask) re-evaluates it."""
    rnd = random.Random(9)
    c = PrefixCache(2, 64 * PAGE, 4, memo=True)
    p = _text(rnd, 3 * STICKY)
    d = c.admit(1, p, None, len(p) - 1, 20 * PAGE, lambda g: True)
    assert d.kind == "miss" and c.snapshot(d.entry, 2 * STICKY) is not None
    q = p + _text(rnd, 500)
    full = (lambda g: g != d.group)
    w = c.admit(2, q, None, len(q) - 1, 20 * PAGE, full)
    assert (w.kind, w.group) == ("wait", d.group) and c.stats["waits_memo"] == 0
    v = c.version
    for i in range(3):
        assert c.admit(2, q, None, len(q) - 1, 20 * PAGE, full) == Decision("wait", d.group)
    assert c.stats["waits_memo"] == 3 and c.version == v and c.stats["waits"] == 4
    c.release(d.entry)  # state changed: re-evaluated (and placed in place now that the entry is idle and the slot free)
    d2 = c.admit(2, q, None, len(q) - 1, 20 * PAGE, lambda g: True)
    assert d2.kind == "inplace" and d2.r == 2 * STICKY and c.stats["waits_memo"] == 3
    assert 2 not in c._wmemo and 2 not in c._hmemo


def test_memo_on_by_default():
    assert PrefixCache(2, 64 * PAGE, 4).memo is True
    prof = S.PROFILES["AGENTX_C22"]
    e = dataclasses.replace(S.engine_config(prof=prof), mtp_k=prof.mtp_k)
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=prof.chunk, max_rows=2, warmed=S.warm_shapes(e), strict=True,
                          spec={"mode": "real", "al": 3.0}, continuous=True, prefix=S.prefix_config(e, prof))
    assert sc.cache is not None and sc.cache.memo is True
