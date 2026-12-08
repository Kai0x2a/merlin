"""Issue 19 (CPU, no Neuron SDK): the replay's DP prefill-packing and sticky-wait accounting, and the AgentX-like sticky
trace that reproduces j17 / j37's packing gap in the 16-chip replay."""

from __future__ import annotations

import random
from types import SimpleNamespace

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, STICKY, PrefixCache
from merlin.serving.glm5_flash.sim import replay as R
from merlin.serving.glm5_flash.sim import sim_runner as SR


def test_sticky_trace_is_deterministic_closed_loop_sessions():
    a = R.build_agentx_sticky_trace(seed=7, n_lanes=3, sessions=2, turns=4)
    b = R.build_agentx_sticky_trace(seed=7, n_lanes=3, sessions=2, turns=4)
    assert [(e.rid, e.prompt_ids, e.max_tokens, e.after_rid, e.think_s) for e in a] == \
        [(e.rid, e.prompt_ids, e.max_tokens, e.after_rid, e.think_s) for e in b]
    assert len(a) == 3 * 2 * 4
    by_rid = {e.rid: e for e in a}
    for e in a:
        if e.after_rid is None:  # a lane's first request
            continue
        prev = by_rid[e.after_rid]
        assert 0.5 <= e.think_s <= 6.0
        if prev.session_id == e.session_id:  # the next turn extends the session's history (a cached prefix)
            assert e.prompt_ids[:len(prev.prompt_ids)] == prev.prompt_ids
            assert 4608 <= len(e.prompt_ids) - len(prev.prompt_ids) <= 18432
        else:  # the lane's next session: a fresh history
            assert e.prompt_ids[0] != prev.prompt_ids[0]
        assert e.safe == len(e.prompt_ids) - 64


class _FakeCache:
    dp = 3

    def __init__(self, script):
        self.script = list(script)  # Decision-like results, one per admit call
        self.room = {0: True, 1: True, 2: True}

    def admit(self, rid, prompt, salt, pre, need, ok):
        return self.script.pop(0)

    def _fit_evicting(self, g, need):
        return (0 if self.room[g] else None), []


def test_sticky_recorder_times_waits_on_the_virtual_clock():
    cache = _FakeCache([SimpleNamespace(kind="wait", group=1), SimpleNamespace(kind="wait", group=1),
                        SimpleNamespace(kind="inplace", group=1), SimpleNamespace(kind="wait", group=None),
                        SimpleNamespace(kind="miss", group=0)])
    clock = SimpleNamespace(now_s=10.0)
    state = SimpleNamespace(sched=SimpleNamespace(cache=cache), clock=clock)
    rec = SR._StickyWaitRecorder(state)
    free = {0: True, 1: False, 2: False}
    ok = lambda g: free[g]  # noqa: E731
    assert cache.admit(5, [], 0, 0, 1, ok).kind == "wait"  # t 10: waits for group 1; group 0 has a slot and room
    clock.now_s = 12.0
    free[0] = False
    assert cache.admit(5, [], 0, 0, 1, ok).kind == "wait"  # t 12: still waiting; now no other group is free
    clock.now_s = 15.0
    assert cache.admit(5, [], 0, 0, 1, ok).kind == "inplace"  # t 15: admitted
    assert rec.waited_reqs == 1 and rec.wait_s == 5.0 and rec.free_s == 2.0  # free only during [10, 12)
    clock.now_s = 16.0
    cache.admit(6, [], 0, 0, 1, ok)  # a non-sticky wait (no room anywhere) is not a sticky wait
    cache.admit(6, [], 0, 0, 1, ok)
    assert rec.waited_reqs == 1 and not rec.open
    # a sticky wait that turns into a no-room wait stops counting as "another group free" from then on
    cache.script = [SimpleNamespace(kind="wait", group=1), SimpleNamespace(kind="wait", group=None),
                    SimpleNamespace(kind="inplace", group=1)]
    free[0] = True
    clock.now_s = 20.0
    cache.admit(7, [], 0, 0, 1, ok)  # t 20: sticky, group 0 free
    clock.now_s = 21.0
    cache.admit(7, [], 0, 0, 1, ok)  # t 21: no room anywhere
    clock.now_s = 25.0
    cache.admit(7, [], 0, 0, 1, ok)  # t 25: admitted
    assert rec.waited_reqs == 2 and rec.wait_s == 5.0 + 5.0 and rec.free_s == 2.0 + 1.0


def test_packing_stats_match_the_scheduler_counters():
    ev = R.build_agentx_sticky_trace(seed=3, n_lanes=8, sessions=2, turns=3)
    s, st = R.run_replay("AGENTX_UC_C32", ev, mtp_k=3)
    by = st["prefill_steps_by_groups"]
    assert len(by) == 4 and sum(by) > 0
    assert 1.0 <= st["prefill_groups_mean"] <= 4.0 and 0.0 < st["prefill_real_shape_pct"] <= 100.0
    assert st["sticky_wait_s_per_req"] >= st["sticky_wait_free_group_s_per_req"] >= 0.0
    assert s.to_dict()["completed_requests"] == len(ev)


def test_recorder_does_not_change_the_replay():
    """The accounting only observes admission: the built-in agentx-mini replay is unchanged with it disabled."""
    ev = R.build_synthetic_trace("agentx-mini")
    s1, _ = R.run_replay("AGENTX_UC_C32", ev, mtp_k=3)
    orig = SR._StickyWaitRecorder.__init__

    def passthrough(self, state):
        orig(self, state)
        state.sched.cache.admit = self._admit  # restore the original admit: no wrapper at all

    SR._StickyWaitRecorder.__init__ = passthrough
    try:
        s2, _ = R.run_replay("AGENTX_UC_C32", ev, mtp_k=3)
    finally:
        SR._StickyWaitRecorder.__init__ = orig
    assert s1.to_dict() == s2.to_dict()


# ------------------------------------------------------------------------------- option B: xmove (sim-only, opt-in)
def _text(seed, n):
    rnd = random.Random(seed)
    return [1000 + rnd.randrange(140000) for _ in range(n)]


def _cached_session(c, rid, p, snap_at, need):
    d = c.admit(rid, p, None, len(p) - 2, need, lambda g: True)
    assert d.kind == "miss" and c.snapshot(d.entry, snap_at) is not None
    c.release(d.entry)
    return d.group


def test_xmove_migrates_a_sticky_hit_instead_of_waiting():
    p = _text(1, 20000)
    q = p + _text(2, 3000)  # the session's next turn: a hit at 18432 >= STICKY on group 0
    full = lambda g: g != 0  # noqa: E731  (group 0 has no free request slot)
    for xmove in (False, True):
        c = PrefixCache(3, 64 * PAGE, 4, xmove=xmove)
        assert _cached_session(c, 1, p, 18432, 12 * PAGE) == 0
        d = c.admit(2, q, None, len(q) - 2, 14 * PAGE, full)
        if not xmove:
            assert d.kind == "wait" and d.group == 0 and c.stats["xmoves"] == 0
            continue
        assert d.kind == "xmove" and d.group == 1 and d.r == 18432 >= STICKY
        exp = c.take_ops()
        n = 18432 // PAGE  # 9 logical pages, 2 per shm chunk
        assert [o[0] for o in exp[0]] == ["xexport"] * 5 + ["xexport_snap"] and exp[1] == exp[2] == []
        assert [o[0] for o in d.ops] == ["ximport"] * 5 + ["ximport_snap"]
        xid = d.ops[0][1]
        assert {o[1] for o in exp[0]} == {o[1] for o in d.ops} == {xid}
        assert sum(len(o[3]) for o in d.ops[:-1]) == sum(len(o[3]) for o in exp[0][:-1]) == n
        assert not c.entries[0] and c.stats["evictions"] == 0  # moved, not evicted
        assert c.stats["xmoves"] == 1 and c.stats["xmoved_pages"] == n and c.stats["cached_tokens"] == 18432
        c.check()
        assert c.snapshot(d.entry, 22528) is not None  # the next turn now hits in group 1
        c.release(d.entry)
        r = q + _text(3, 1000)
        assert c.lookup(r, None, len(r) - 2)[0][:2] == (22528, 1)


def test_xmove_waits_when_no_other_group_can_take_it():
    p = _text(4, 20000)
    q = p + _text(5, 3000)
    c = PrefixCache(2, 64 * PAGE, 4, xmove=True)
    _cached_session(c, 1, p, 18432, 12 * PAGE)
    assert c.admit(2, q, None, len(q) - 2, 14 * PAGE, lambda g: False).kind == "wait"  # no slot anywhere
    assert c.admit(2, q, None, len(q) - 2, 70 * PAGE, lambda g: g == 1).kind == "wait"  # no room in group 1
    shallow = p[:5000]
    c2 = PrefixCache(2, 64 * PAGE, 4, xmove=True)
    _cached_session(c2, 1, shallow, 4096, 4 * PAGE)  # a hit below STICKY is never sticky: a miss elsewhere
    d = c2.admit(2, shallow + _text(6, 500), None, 5498, 4 * PAGE, lambda g: g == 1)
    assert d.kind == "miss" and d.group == 1 and c2.stats["xmoves"] == 0
    assert c.take_ops() == [[], []] and c.stats["xmoves"] == 0


def test_xmove_is_never_on_outside_the_sim():
    """Engine.run_ops has no xexport / ximport: the service's prefix config never turns xmove on."""
    for name in ("AGENTX_UC_C32", "AGENTX_C22"):
        prof = S.PROFILES[name]
        cfg = S.prefix_config(SimpleNamespace(kda_snaps=S.kda_snaps(prof)), prof)
        assert cfg is not None and "xmove" not in cfg


def test_xmove_cost_is_priced_per_page_and_snapshot():
    from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel
    from merlin.sim.schema import StepSummary

    m = Glm5CostModel(Glm5CostConfig.agentx_uc_c32())
    step = StepSummary(step_kind="prefill", groups_total=4, groups_busy=1, extra={"xmove_pages": 9, "xmove_snaps": 1})
    assert m._kv_ops_ms(step) == 9 * 2.0 + 10.0


# ------------------------------------------------------------------- option A: TP16 x DP2 (cost model + replay layout)
def _cost(**kw):
    from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel

    return Glm5CostModel(Glm5CostConfig.agentx_uc_c32().with_overrides(kw))


def test_wide_tp_prices_the_tp8_per_rank_shape_times_the_j41_ratio():
    from merlin.sim.schema import StepSummary

    tp8, tp16 = _cost(), _cost(tp=16, dp=2, arena_cp=16)

    def pre(t, c, groups):
        return StepSummary(step_kind="prefill", groups_total=groups, groups_busy=groups, prefill_chunk=t,
                           max_context=c, extra={"shape_t": t, "shape_c": c, "host_snap_ops": 1})

    def ver(b, c, groups):
        return StepSummary(step_kind="verify", groups_total=groups, groups_busy=groups, decode_rows=b * groups,
                           verify_blocks=b * groups // 4, draft_tokens=3, max_context=c,
                           extra={"shape_b": b, "shape_c": c, "pipelined": True})

    for c, r in ((65536, 1.094), (131072, 1.119), (32768, 1.094), (1048576, 1.119)):  # (flat past the probes)
        assert abs(tp16.price_step(pre(4096, c, 2)).device_ms - r * tp8.price_step(pre(2048, c, 4)).device_ms) < 1e-6
    for c, r in ((32768, 1.111), (131072, 1.154), (393216, 1.105)):
        assert abs(tp16.price_step(ver(32, c, 2)).device_ms - r * tp8.price_step(ver(16, c, 4)).device_ms) < 1e-6
    mid = tp16._ratio_at(tp16.cfg.wide_tp_verify_ratio, 65536, False)
    assert 1.111 < mid < 1.154
    # the host snapshot moves half the bytes per rank (KDA heads split over 16 ranks)
    assert abs(tp16.price_step(pre(4096, 65536, 2)).kv_transfer_ms - tp8.price_step(pre(2048, 65536, 4)).kv_transfer_ms / 2) < 1e-9
    assert _cost(tp=16, dp=2, arena_cp=16, wide_tp_extrapolate=True)._ratio_at(
        tp16.cfg.wide_tp_prefill_ratio, 262144, True) > 1.119


def test_tp16_layout_replays():
    ev = R.build_agentx_sticky_trace(seed=3, n_lanes=8, sessions=2, turns=3)
    s, st = R.run_replay("AGENTX_UC_C32", ev, mtp_k=3, profile_overrides=R.OPTION_A_PROFILE,
                         cost_overrides=R.OPTION_A_COST)
    assert len(st["prefill_steps_by_groups"]) == 2 and s.to_dict()["completed_requests"] == len(ev)
