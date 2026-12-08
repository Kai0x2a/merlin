"""Issue 19 (CPU, no Neuron SDK): the replay's DP prefill-packing and sticky-wait accounting, and the AgentX-like sticky
trace that reproduces j17 / j37's packing gap in the 16-chip replay."""

from __future__ import annotations

from types import SimpleNamespace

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
