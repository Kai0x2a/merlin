"""DSPARK on the multi-rank CPU emulation (gloo, one process per rank; tiny synthetic target + tiny synthetic drafter):
greedy speculative decoding gives exactly the tokens of plain greedy decoding (docs/perf/dspark.md section 7).

One run per mode on the same request script (tp 2 x dp 4, global layers CP over the DP groups, SP prefill):
  plain   the base Scheduler, no drafter
  real    DSparkScheduler + the drafter's own drafts (random weights: mostly rejected; exercises context writes,
          proposals, verify blocks, streak start / end and the ring sync)
  oracle  the same, the drafts replaced by the plain run's continuation with injected errors (all accepted / first
          wrong / mixed): multi-token accepts, max_tokens cuts inside a block
Requests: rid 0 cold 700-token prompt (SP prefill, verify steps alone); rid 1 arrives when rid 0 has 9 tokens (plain
steps, streak ends); after both, rid 2 = rid 0's prompt + 50 (prefix hit: lsync at its first verify step).
Also: the engine drafter's proposals for rid 0 equal the CPU reference drafter (draft_ref) on the reference model's
features.
"""

from __future__ import annotations

import os
import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof, _stripes  # noqa: E402

N = 3
MAXTOK = {0: 37, 1: 20, 2: 26, 3: 6}


def _prompts(cfg):
    rng = random.Random(5)
    p0 = [rng.randrange(5, cfg.vocab_size) for _ in range(700)]
    p1 = [rng.randrange(5, cfg.vocab_size) for _ in range(300)]
    p2 = p0 + [rng.randrange(5, cfg.vocab_size) for _ in range(50)]
    p3 = [rng.randrange(5, cfg.vocab_size) for _ in range(4 * 512 + 600)]  # SP prefill: full chunks + a tail
    return {0: p0, 1: p1, 2: p2, 3: p3}


def _override(plain_out, prompts):
    """Oracle drafts: the plain run's continuation after the anchor, with an error pattern chosen by position."""
    def f(rid, anchor, apos, drafts):
        L = len(prompts[rid])
        j = apos - L  # the anchor is output token j (prompt end: j = 0)
        true = plain_out[rid][j + 1:j + 1 + N] + [0] * N
        true = true[:N]
        pat = apos % 4
        if pat == 1:      # first draft wrong
            true[0] = (true[0] + 1) % 1024
        elif pat == 2:    # last draft wrong
            true[-1] = (true[-1] + 1) % 1024
        return true       # pat 0 / 3: all correct
    return f


def _window() -> int:
    """The synthetic drafter's sliding window (env DSPARK_TEST_WINDOW; 64 by default: a 72-slot ring)."""
    return int(os.environ.get("DSPARK_TEST_WINDOW", "64"))


def _cfg_d128(tp):
    """The nkilib fused local block's shape (head_dim 128, 1 KV head per rank), as test_attn_local_cpu."""
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import CFG
    from merlin.serving.ergo.reference.config import tiny_config
    return tiny_config(**dict(CFG, num_attention_heads=16, num_key_value_heads=tp, head_dim=128, hidden_size=2048))


def _rank(rank, tp, dp, port, out_path, block, mode, oracle_path, local="torch"):
    import torch.distributed as dist
    if local != "torch":
        os.environ.update(NKI_SIMULATOR="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LOGICAL_NC_CONFIG="2")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.dspark.drafter import attach, synth_draft
    from merlin.serving.ergo.dspark.sched import DSparkScheduler
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    lone = mode.endswith("_lone")  # one request only: every decode step after its prompt is a verify step
    mode = mode.replace("_lone", "")
    cfg, lay = (_cfg_d128(tp) if lone else _cfg(tp)), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", block)
    ops.set_option("block_prefill", block)
    if local != "torch":
        ops.set_option("local_attn", local)  # (transposes the local layers' wqkv)
    prof = replace(_prof(True), sp_prefill=True, max_seqs=3, dspark_n=0 if mode == "plain" else N)
    log = []
    if mode != "plain":
        d = attach(ops, n=N, src=synth_draft(cfg, window=_window()))
        prompts = _prompts(cfg)
        if mode == "oracle":
            with open(oracle_path, "rb") as f:
                d.override = _override(pickle.load(f)[0], prompts)
        d.log = log  # the engine drafter's own proposals (parity check)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    if mode == "real":  # the whole warm-up plan (plain + dspark: verify block + ring sync, tracked decode alone / next
        #                 to other groups, mirrors of the plain prefill / SP cases), then reset
        from merlin.serving.ergo.neuron.engine.warmup import make_batch, plan, reset_kv
        cases, _ = plan(prof, ops, groups=dp)
        kinds = [c["kind"] for c in cases if c["kind"].startswith("spec_")]
        assert kinds[:3] == ["spec_verify", "spec_decode", "spec_decode_all"] and "spec_mirror" in kinds, kinds
        for j, c in enumerate(cases):
            b = make_batch(c, 90000 + j, dp, GP + 1, 32, ops.ns)
            if c["kind"].startswith("spec_"):
                assert b.spec and any(op[0] == "lsync" for lst in b.ops for op in lst) == (c["kind"] == "spec_verify")
            eng.forward(b)
        reset_kv(ops)
        assert ops.dspark.ring_rid is None and int((ops.dspark.RP >= 0).sum()) == 0
        log.clear()
        import logging  # the serving steps' dspark graphs: decode / verify kinds are covered by the warm-up (j354)
        ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
        ondemand = []

        class _H(logging.Handler):
            def emit(self, rec):
                m = rec.getMessage()
                if "ON-DEMAND GRAPH" in m and " dspark " in m:
                    ondemand.append(m.split(" dspark ")[1][:200])
        logging.getLogger("ergo.service").addHandler(_H())
    sched = (Scheduler if mode == "plain" else DSparkScheduler)(prof, dp, cp=_stripes(dp, True))
    prompts = _prompts(cfg)
    sched.add(0, prompts[0], MAXTOK[0], ignore_eos=True)
    outs, steps, added = {}, [], ({1, 2, 3} if lone else set())
    while True:
        if 1 not in added and len(outs.get(0, ())) >= 9:
            sched.add(1, prompts[1], MAXTOK[1], ignore_eos=True)
            added.add(1)
        if 2 not in added and 0 in outs and len(outs.get(1, ())) == MAXTOK[1] and len(outs[0]) == MAXTOK[0]:
            sched.add(2, prompts[2], MAXTOK[2], ignore_eos=True)
            added.add(2)
        if 3 not in added and len(outs.get(2, ())) == MAXTOK[2]:  # (j354: a tracked SP prefill tail, warmed)
            sched.add(3, prompts[3], MAXTOK[3], ignore_eos=True)
            added.add(3)
        b = sched.schedule()
        if b is None:
            break
        res = eng.forward(b)
        steps.append((b.kind, len(b.seqs), bool(b.spec and next(iter(b.spec.values())).get("drafts") is not None),
                      sum(1 for lst in b.ops for op in lst if op[0] == "lsync")))
        for rid, tok, _ in sched.complete(b, res):
            outs.setdefault(rid, []).append(tok)
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if mode == "real":
        assert not ondemand, ondemand  # (j354: no dspark graph compiles on demand after the warm-up)
    if rank == 0:
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        st = dict(sched.stats, fused_calls=AL.CPU_CALLS[0], fused_check=list(AL.CHECK))
        with open(out_path, "wb") as f:
            pickle.dump((outs, st, steps, log), f)
    dist.barrier()


def _run(tmp_path, tp, dp, block, mode, oracle_path=None, local="torch"):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{mode}_{local}_b{block}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, mode, oracle_path, local))
          for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=900)
        assert p.exitcode == 0
    return out, pickle.load(open(out, "rb"))


def _ref_drafts(log, prompts, outs, tp):
    """draft_ref proposals for rid 0's logged anchors, on the CPU reference model's layer outputs."""
    from merlin.serving.ergo.dspark.draft_ref import DSparkDraft
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth
    cfg = _cfg(tp)
    ref = reference_from_synth(Synth(cfg, 3))
    src = synth_draft(cfg, window=_window())
    seq = prompts[0] + outs[0]
    st = ref.new_state()
    x = ref.embed(torch.tensor(seq))
    caps = {}
    layers = src.cfg["dflash_config"]["target_layer_ids"]
    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            x = ref.layer(i, x, [st], [(0, len(seq))])
            if i in layers:
                caps[i] = x.clone()
    feats = torch.stack([caps[i] for i in layers], dim=1)
    dm = DSparkDraft((src.cfg, src.W), ref.ckpt.get("tok_embeddings.weight").float(), ref.w("output.weight"))
    pos = torch.arange(len(seq))
    K, V = dm.context(feats, pos)
    out = []
    for rid, anchor, apos, d in log:
        if rid != 0:
            continue
        hid = dm.block(torch.tensor([anchor]), torch.tensor([apos]), K, V, pos, N)
        dr, _, _ = dm.sample(hid, torch.tensor([anchor]))
        out.append((d, dr[0].tolist()))
    return out


@pytest.mark.parametrize("block", [1, 4])
def test_dspark_tokens_equal_plain_greedy(tmp_path, block):
    tp, dp = 2, 4
    plain_path, (plain, pstats, _, _) = _run(tmp_path, tp, dp, block, "plain")
    assert sorted(plain) == [0, 1, 2, 3] and all(len(plain[r]) == MAXTOK[r] for r in plain), {r: len(v) for r, v in plain.items()}
    _, (real, rstats, rsteps, rlog) = _run(tmp_path, tp, dp, block, "real")
    assert real == plain
    assert rstats["spec_steps"] > 0 and rstats["lsyncs"] >= 2, rstats
    assert any(lc for *_, lc in rsteps)  # the ring sync really ran (prefix hit / streak restart)
    print("real", {k: rstats.get(k) for k in ("decode_steps", "spec_steps", "spec_accepted", "lsyncs")})
    _, (orc, ostats, osteps, _) = _run(tmp_path, tp, dp, block, "oracle", plain_path)
    print("plain decode steps", pstats["decode_steps"], "oracle",
          {k: ostats.get(k) for k in ("decode_steps", "spec_steps", "spec_accepted", "spec_tokens", "lsyncs")})
    assert orc == plain
    assert ostats["spec_accepted"] > ostats["spec_steps"], ostats  # multi-token accepts
    assert ostats["decode_steps"] < pstats["decode_steps"], (ostats, pstats)
    if block == 1:  # the engine drafter == the CPU reference drafter (rid 0: tracked from its first prompt row)
        pairs = _ref_drafts(rlog, _prompts(_cfg(tp)), plain, tp)
        assert len(pairs) > 5
        same = sum(a == b for a, b in pairs)
        print("drafter parity", same, "/", len(pairs), pairs[:3])
        assert same == len(pairs), pairs[:5]


@pytest.mark.parametrize("block", [4])
def test_dspark_verify_with_fused_local_attention(tmp_path, block, monkeypatch):
    """C1 runs local_attn=fused: a verify block's local layers take "fused_v" (attn: the S tokens' K / V gathered over
    attn_dp and written by torch, then the nkilib block without its own cache write). A lone request (every decode step
    after its prompt is a verify step), block 4 = the whole 4-layer model in one region (the multi-layer region shape
    of C1's block 16): every fused_v call is checked against attn_body's gathered-branch math on the same inputs (worst
    < 1e-2); tokens vs plain greedy on the torch path are reported, not asserted (bf16 inside the block flips near-ties
    of the random weights)."""
    tp, dp = 2, 4
    plain_path, (plain, pstats, _, _) = _run(tmp_path, tp, dp, block, "plain_lone")
    assert len(plain[0]) == MAXTOK[0]
    monkeypatch.setenv("ERGO_LOCAL_CHECK", "1")  # (inherited by the spawned ranks)
    _, (orc, ostats, _, _) = _run(tmp_path, tp, dp, block, "oracle_lone", plain_path, local="fused")
    chk = ostats.pop("fused_check")
    same = sum(a == b for a, b in zip(orc[0], plain[0]))
    print("fused verify", {k: ostats.get(k) for k in ("decode_steps", "spec_steps", "spec_accepted", "fused_calls")},
          "checks", len(chk), "worst", sorted(chk)[-3:], "tokens equal to plain", same, "/", len(plain[0]))
    assert ostats["spec_steps"] > 3 and ostats["spec_accepted"] > 0, ostats
    assert ostats["fused_calls"] > 0, ostats  # the verify steps ran the nkilib block
    assert len(chk) > 20 and max(e for e, _, _ in chk) < 1e-2, (len(chk), sorted(chk)[-3:])


def test_dspark_drafter_multichunk_context(tmp_path, monkeypatch):
    """A drafter window of 600 (ring 608) and CH_PRE = 64: the prompt's SP prefill pieces need several fixed-size
    context-write chunks per step; the engine drafter still equals draft_ref and the tokens equal plain greedy."""
    monkeypatch.setenv("DSPARK_TEST_WINDOW", "600")
    monkeypatch.setenv("ERGO_DSPARK_CH_PRE", "64")  # 175-row SP pieces -> 3 chunks per prefill step
    tp, dp = 2, 4
    _, (plain, _, _, _) = _run(tmp_path, tp, dp, 1, "plain")
    _, (real, rstats, _, rlog) = _run(tmp_path, tp, dp, 1, "real")
    assert real == plain
    pairs = _ref_drafts(rlog, _prompts(_cfg(tp)), plain, tp)
    assert len(pairs) > 5 and sum(a == b for a, b in pairs) == len(pairs), pairs[:5]
