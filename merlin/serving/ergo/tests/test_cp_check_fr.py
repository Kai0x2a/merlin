"""cp_check's fr-restart scenario (engine2; the device check that caught the nki2 T=256 regression behind j397 / j412):
its schedule really contains the failing shape (lone-group prefix-hit prefills at start 128 with 17-64 tail rows), and
the reference's SP replay gives every group a piece table covering the whole chunk."""

import json
import random

from merlin.serving.ergo.neuron.engine.batch import window_first_page
from merlin.serving.ergo.neuron.engine.cp_check import FR_PROF, FrRestarts, _profile, sp_replay
from merlin.serving.ergo.neuron.engine.layout import PRESETS
from merlin.serving.ergo.service.scheduler import Scheduler


def _run(spec, over):
    lay = PRESETS["v1cpsg-c32-t"]
    sched = Scheduler(_profile(47, 63, 1024, 1 << 20, 0, over), lay.attn_dp, cp=8,
                      split_from=lay.kv_split_from // 128, split_rep=lay.kv_split_rep_pages)
    fr = FrRestarts(spec, 4096, 1)
    fr.start(sched)
    rng = random.Random(0)
    steps = []
    while (b := sched.schedule()) is not None:
        steps.append(b)
        fr.after(sched, sched.complete(b, {s.rid: rng.randrange(3, 4096) for s in b.seqs if s.sample}))
    return steps, fr


def test_fr_restart_scenario_has_lone_group_hits():
    steps, fr = _run({"max_tokens": [40, 45, 50, 55]}, FR_PROF)
    assert fr.rid == 20 and len(fr.out) == 20
    lone = [(b.step, s.n) for b in steps for s in b.seqs
            if s.n > 1 and s.start == 128 and len({x.group for x in b.seqs}) == 1]
    assert sum(17 <= n <= 64 for _, n in lone) >= 4 and any(n < 17 for _, n in lone), lone


def test_sp_replay_covers_every_piece_group():
    over = dict(FR_PROF, sp_prefill=True, sp_oldest=True)
    steps, _ = _run(json.loads("{}"), over)
    n_sp = 0
    for b in steps:
        b2 = sp_replay(b)
        if b2 is b:
            continue
        n_sp += 1
        assert sum(s.sample for s in b2.seqs) == sum(s.sample for s in b.seqs)
        for s in b2.seqs:
            assert s.lbase <= window_first_page(s.start) and (s.end - 1) // 128 - s.lbase < len(s.lpages)
            assert len(s.gpages) * 128 >= s.end
    assert n_sp > 0
