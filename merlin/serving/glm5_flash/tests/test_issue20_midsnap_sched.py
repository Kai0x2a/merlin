"""Issue 20 (opt-in, Profile.kda_midsnap -> EngineConfig.kda_midsnap): KDA snapshots inside a prefill chunk. The scheduler
no longer splits a chunk at a snapshot position; the chunk carries the offset (`PrefillChunk.snap`), its kernel writes
the state there to the KDA pools' staging row (`EngineConfig.kda_stage`) and a ("snap", kda_stage, idx) op copies it
out. The stub engine models the staging row (the state of the chunk's first `snap` tokens; "dirty" after a chunk
without one), so every reuse checks the snapshot's tokens. Off by default: nothing changes."""

import dataclasses
import random

import pytest
import torch

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.tests import test_prefix_cache as TP


@pytest.fixture
def midsnap(monkeypatch):
    orig = TP.ecfg

    def ecfg(snaps=6, arena=None):
        e, prof = orig(snaps, arena)
        return dataclasses.replace(e, kda_midsnap=True), prof

    monkeypatch.setattr(TP, "ecfg", ecfg)


class _Log(TP.Rig):
    """A Rig that also records every prefill item (start, length, snap) and every op."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.items, self.ops = [], []

    def step(self):
        plan = self.sc.plan()
        if plan is None:
            return False
        if plan.ops:
            self.ops += [op for gops in plan.ops for op in gops]
        if plan.kind == "prefill":
            self.items += [(it.start, len(it.ids), getattr(it, "snap", 0)) for it in plan.items if it is not None]
        self.log.append((plan.kind, plan.shape, plan.ops))
        if plan.ops:
            self.eng.run_ops(plan.ops)
        if plan.kind == "prefill":
            toks = self.sc.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
        else:
            toks = self.sc.apply_spec(plan, self.eng.spec_read(self.eng.spec_launch(plan)))
        for rid, t, _ in toks:
            self.out.setdefault(rid, []).append(t)
        self._drain()
        self.sc.cache.check()
        return True


def _sessions(r, seed=1):
    ps = TP.turns(seed, 20000, [1500, 3000, 2500])
    for i, p in enumerate(ps):
        r.add(10 + i, p, max_tokens=12)
        r.run()
        assert r.out[10 + i] == TP.greedy(p, 12)
    return ps


def test_off_by_default():
    e = S.engine_config(prof=S.PROFILES["AGENTX_UC_C32"])
    assert e.kda_midsnap is False
    r = _Log()
    _sessions(r)
    assert all(m == 0 for _, _, m in r.items)
    assert not any(op[0] == "snap" and op[1] == r.e.kda_stage for op in r.ops)


def test_midsnap_reuses_without_splitting(midsnap):
    """The same sessions with 64-aligned snapshots: every follow-up reuses floor64(L - 2) tokens as with the split
    form, but no chunk is cut short at a snapshot (each prompt's chunks are full but its last), the snapshots come
    from the staging row, and the stub checks each reused KDA state token by token."""
    r = _Log()
    ps = _sessions(r)
    for i in (1, 2, 3):
        assert r.cached[10 + i] == (len(ps[i - 1]) - 2) // 64 * 64
    assert any(m for _, _, m in r.items)
    assert all(m % 64 == 0 and 0 <= m < n for _, n, m in r.items)
    stage = [op for op in r.ops if op[0] == "snap" and op[1] == r.e.kda_stage]
    assert len(stage) >= 3
    plain = _Log()  # the split form (64-aligned snapshots, each cutting its chunk) on the same sessions
    plain.sc.midsnap = False
    _sessions(plain)
    assert [plain.cached[k] for k in sorted(plain.cached)] == [r.cached[k] for k in sorted(r.cached)]
    assert len(r.items) < len(plain.items)  # fewer prefill chunks (steps)
    assert sum(n for _, n, _ in r.items) == sum(n for _, n, _ in plain.items)  # the same tokens prefilled


@pytest.mark.parametrize("seed", range(4))
def test_random_sessions_midsnap(midsnap, seed):
    """Random sessions, divergences and arrivals against a small arena (snapshot-slot evictions included) with
    mid-chunk snapshots: every output right, every reused state checked by the stub."""
    rnd = random.Random(seed)
    r = _Log(snaps=3, arena=48 * TP.PAGE)
    sess, want, rid = {}, {}, 1
    for _ in range(40):
        k = rnd.randrange(6)
        prev = sess.get(k)
        if prev is None or rnd.random() < 0.1:
            p = [800000 + k] + TP.text(rnd.randrange(10 ** 6), rnd.randrange(100, 12000))
        elif rnd.random() < 0.15:
            p = prev[:rnd.randrange(1, len(prev))] + TP.text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        else:
            p = prev + TP.text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        sess[k] = p
        n = rnd.randrange(1, 30)
        r.add(rid, p, max_tokens=n, safe=len(p) - rnd.randrange(0, 3))
        want[rid] = TP.greedy(p, n)
        rid += 1
        for _ in range(rnd.randrange(0, 30)):
            r.step()
    r.run()
    assert r.out == want
    assert r.sc.cache.stats["hits"] > 0
    assert any(m for _, _, m in r.items)


def test_settings(monkeypatch):
    """Profile.kda_midsnap is the only switch: EngineConfig.kda_midsnap follows it (with prefix reuse only), no served
    profile sets it, and the snapshot alignment defaults to 64 with it on."""
    prof = S.PROFILES["AGENTX_UC_C32"]
    monkeypatch.delenv("GLM_SNAP_ALIGN", raising=False)
    monkeypatch.delenv("GLM_PREFIX_CACHE", raising=False)
    assert not any(p.kda_midsnap for p in S.PROFILES.values())
    e = S.engine_config(prof=prof)
    assert not e.kda_midsnap and S.prefix_config(e, prof)["align"] == S.SNAP_ALIGN_DEFAULT
    on = dataclasses.replace(prof, kda_midsnap=True)
    e = S.engine_config(prof=on)
    assert e.kda_midsnap and e.kda_stage == e.kda_slots and S.prefix_config(e, on)["align"] == 64
    monkeypatch.setenv("GLM_SNAP_ALIGN", "128")
    assert S.prefix_config(e, on)["align"] == 128
    monkeypatch.delenv("GLM_SNAP_ALIGN")
    monkeypatch.setenv("GLM_PREFIX_CACHE", "0")  # no prefix reuse: no mid-chunk snapshots either
    assert not S.engine_config(prof=on).kda_midsnap


def test_engine_region_writes_staging_row(monkeypatch):
    """`_attn_kda_prefill(mid=(stage, s))` (eager, collectives / mHC stubbed): the chunk's new state goes to its slot
    and the snapshot state to the staging row; without `mid` the call (and its kda_prefill call) is the plain one."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import kda

    calls = []

    def fake_prefill(h, w, conv, ssm, nv, snap=None):
        calls.append(snap)
        out = (h.float(), conv + 1, ssm + 1)
        return out if snap is None else out + ((conv + 7, ssm + 7),)

    monkeypatch.setattr(kda, "kda_prefill", fake_prefill)
    monkeypatch.setattr(E.mhc, "hc_pre_norm", lambda s, *a, **k: (s, None))
    monkeypatch.setattr(E, "_ag", lambda x, _g: x)
    monkeypatch.setattr(E, "_rs", lambda x, _g: x)
    conv = torch.zeros(5, 3, 6, dtype=torch.bfloat16)
    ssm = torch.zeros(5, 2, 4, 4)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    w = {"hc": {"attn": None, "in_norm": None}, "attn": {}}
    E._attn_kda_prefill(torch.zeros(4, 8), w, conv, ssm, i32([2]), i32(64), i32(4), None, 1e-5,
                        (i32([4]), i32(128)))
    assert calls[-1] is not None and int(calls[-1]) == 128
    assert torch.equal(ssm[2], torch.ones(2, 4, 4)) and torch.equal(ssm[4], torch.full((2, 4, 4), 7.0))
    assert torch.equal(conv[4].float(), torch.full((3, 6), 7.0)) and not ssm[[0, 1, 3]].any()
    E._attn_kda_prefill(torch.zeros(4, 8), w, conv, ssm, i32([1]), i32(0), i32(4), None, 1e-5)
    assert calls[-1] is None and torch.equal(ssm[4], torch.full((2, 4, 4), 7.0))
    assert E._mid({}) == () and len(E._mid({"mid": (1, 2)})) == 1
