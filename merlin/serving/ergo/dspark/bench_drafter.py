"""Drafter-only device bench (dspark; no target weights): the DSpark drafter's per-step device time at C1 shapes,
split into ctx-write / layers / head regions, swept over the attention window (ring) and markov_w1 placement.

64 ranks (layout v1cp-c32: TP16 x DP4, as the engine), the real drafter weights (ERGO_DSPARK_DIR, default
/scratch/models/ergo/dspark), the target's embedding / LM-head vocab shards and the target layers' outputs (caps) /
head pair synthetic. Per config: a verify block of S = n + 1 pieces (one per DP group) at context `ctx`, run
--iters times: synced per-part times (split regions) and the fused region (synced and unsynced launch -> read-back).

    python -m merlin.serving.ergo.dspark.bench_drafter --world 64 --out DIR \\
        --configs '[{"window": 32768}, {"window": 4096}, {"window": 2048}, {"window": 1024}, {"window": 1024, "kt": 0},
                    {"window": 32768, "w1_rep": 1}]'     # kt: K ring layout (1 transposed, 0 row-major)
    python -m merlin.serving.ergo.dspark.bench_drafter --cpu --world 8 --out /tmp/bd     # smoke (tiny synthetic drafter, gloo)

Writes DIR/bench_drafter.json (rank 0); prints one ROW line per config.

Batched (C32, docs/perf/dspark.md section 12): a config with "batch": B uses the BatchDrafter with B ring slots (torch
ring path) on a C32 verify step of B / dp rids per DP group, n + 1 rows each (warm_batch_b's specb_verify at r = S * B
/ dp rows per group): the fused region's synced / unsynced ms, and with --queued its device ms with and without the
collectives (the plan fixed, launched back to back):

    python -m merlin.serving.ergo.dspark.bench_drafter --world 64 --queued --out DIR \
        --configs '[{"window": 4096, "ring": "nki"}, {"batch": 32, "window": 4096}, {"batch": 8, "window": 4096}]'

--check (device correctness, j338's garbage drafts): per config, one step's device regions against the same functions
run eagerly on CPU (gloo collectives) on read-back copies of the same weights / ring / inputs: the fused region's
[drafts | k | g] and ring write, the layers part (x, e, k / g), and the head part alone on the device's x / e. Plus
an all-gather / all-reduce probe over the world at payload widths 2 / 258 (the head's, unaligned) / 384, and 3
chained all-gathers whose outputs are read only at the region's end (`late*`: j338's head pattern).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import socket
import statistics
import sys
import time
from types import SimpleNamespace


def _ag_probe(x, *, ag):
    return ag(x, "world")


def _ar_probe(x, *, ar):
    return ar(x, "world")


def _late_probe(x, rk, *, ag, n: int):
    """n chained world all-gathers (each payload made from the previous gather's output, as the drafter head's Markov
    steps); a slice of EVERY gather's output is read only at the region's end (j338's head read its ids that way and
    got [0, 0, d3]; engine2's multi-row block bug, docs/perf/multirow-block-decode.md, looks alike)."""
    import torch
    saved = []
    for _ in range(n):
        g = ag(x, "world")                          # [world, C]
        saved.append(g[:, 1:2])                     # read late
        x = g[1:2] + 1.0 + rk * 10000.0             # the next payload from this gather's output
    return torch.cat(saved, dim=1)                  # [world, n]


class _NoColl:
    """Shape-preserving stand-ins for the drafter's collectives (bench --queued: the collectives' share of each part's
    device time; values are wrong, timing only)."""

    def __init__(self, lay):
        self.size = {"attn_tp": lay.attn_tp, "attn_dp": lay.attn_dp, "world": lay.world}

    def ar(self, t, name):
        return t * 1.0

    def ag(self, t, name):
        return t.repeat((self.size[name],) + (1,) * (t.dim() - 1))


def _rank(rank: int, cores: list, port: int, args) -> None:
    if not args.cpu:
        os.environ["NEURON_RT_NUM_CORES"] = "1"
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
        os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)  # host plan only (64 ranks on a shared host); --check's CPU part raises it
    torch._dynamo.config.cache_size_limit = 4096  # (as ergo/neuron/runtime.py: every config / part variant is a
    torch._dynamo.config.recompile_limit = 4096   #  graph of the same compiled functions; j353 hit the default 8)
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    if not args.cpu:
        import libtorch_neuronx_lite  # noqa: F401
        torch.zeros(1, device="neuron:0").cpu()
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
    from .batch_drafter import BatchDrafter, warm_batch_b
    from .drafter import CheckpointSource, Drafter, _bucket, bench_verify_batch, synth_draft

    t0 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    if args.cpu:
        from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import _cfg, _layout
        tcfg, lay = _cfg(2), _layout(2, len(cores) // 2, True)
        dev, mm = torch.device("cpu"), torch.float32
        src = synth_draft(tcfg, window=256)
        V, H = tcfg.vocab_size, tcfg.hidden_size
    else:
        from merlin.serving.ergo.neuron.engine import bringup as B
        lay = B._layout(len(cores), args.layout)
        dev, mm = torch.device("neuron:0"), torch.bfloat16
        src = CheckpointSource(os.environ.get("ERGO_DSPARK_DIR") or None)
        V, H = src.cfg["vocab_size"], src.cfg["hidden_size"]
    NO.MM = mm
    world, dp = lay.world, lay.attn_dp
    g = lay.attn_coords(rank)[0]
    vs = V // lay.lm_tp
    li = rank % lay.lm_tp
    gen = torch.Generator().manual_seed(1234 + rank)
    times: dict = {}

    def timed(name, fn, *a, **k):
        if not ops.profile:
            return fn(*a, **k)
        t = time.perf_counter()
        out = fn(*a, **k)
        o = out[0] if isinstance(out, (tuple, list)) else out
        o.reshape(-1)[:1].cpu()
        times.setdefault(name, []).append((time.perf_counter() - t) * 1e3)
        return out
    ops = SimpleNamespace(layout=lay, rank=rank, g=g, dev=dev, lp=64, profile=False,
                          coll=make_coll(lay, rank, cpu=args.cpu), cfg=SimpleNamespace(hidden_size=H, vocab_size=V),
                          _timed=timed,  # emb / out: dtype on the host (lite .to(dev, dtype) raised, j337)
                          emb=(torch.randn(vs, H, generator=gen) * 0.02).to(mm).to(dev),
                          out=(torch.randn(vs, H, generator=gen) * 0.02).to(mm).to(dev),
                          vlo=torch.tensor(li * vs, dtype=torch.long, device=dev), caps={}, samp={}, pieces={})

    def hbm():
        if args.cpu:
            return None
        from merlin.serving.ergo.neuron.engine import bringup as B
        t = torch.tensor([float(B.hbm(cores[rank]).get("total", 0))])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return round(float(t) / 2**30, 3)

    def hsync():  # host barrier by a gloo all-reduce (dist.barrier() raised on the neuron ranks, PrivateUse1 hooks)
        dist.all_reduce(torch.zeros(1))

    def amax(v: float) -> float:  # max over ranks (host gloo)
        t = torch.tensor([float(v)])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t)

    def _sum(v: float) -> float:
        t = torch.tensor([float(v)])
        dist.all_reduce(t)
        return float(t)

    def probes():
        comp = (lambda f: f) if args.cpu else _compiler()
        out = {}
        for C in (2, 258, 384):
            x = (torch.arange(C, dtype=torch.float32) + rank * 1000).view(1, C)
            exp = torch.stack([torch.arange(C, dtype=torch.float32) + r * 1000 for r in range(world)])
            got = comp(_ag_probe)(x.to(dev), ag=ops.coll.ag).cpu().view(world, C)
            out[f"ag{C}_bad_ranks"] = int(_sum(float(not torch.equal(got, exp))))
            out[f"ag{C}_maxdiff"] = round(amax((got - exp).abs().max().item()), 4)
            got = comp(_ar_probe)(x.to(dev), ar=ops.coll.ar).cpu().view(1, C)
            out[f"ar{C}_maxdiff"] = round(amax((got - exp.sum(0, keepdim=True)).abs().max().item()), 4)
        for C in (258, 384):  # chained gathers read late: expected [1 + 1000 r, 1002 + 10^4 r, 11003 + 10^4 r]
            x = (torch.arange(C, dtype=torch.float32) + rank * 1000).view(1, C)
            rv = torch.arange(world, dtype=torch.float32)
            exp = torch.stack([1 + 1000 * rv, 1002 + 10000 * rv, 11003 + 10000 * rv], dim=1)
            got = comp(_late_probe)(x.to(dev), torch.tensor(float(rank)).to(dev), ag=ops.coll.ag, n=3).cpu()
            bad = (got - exp).abs() > 0.5                                   # [world, 3]
            out[f"late{C}_bad_ranks_by_step"] = [int(_sum(float(bad[:, i].any()))) for i in range(3)]
            out[f"late{C}_bad_rows_by_step_rank0"] = [int(bad[:, i].sum()) for i in range(3)]
            if rank == 0:
                out[f"late{C}_rank0_rows0to3"] = got[:4].tolist()
        return out

    def check(d, pair):
        """One step: device regions vs the same functions eager on CPU (gloo) on read-back copies."""
        from merlin.serving.ergo.neuron.engine.neuron_ops import Coll
        from .drafter import prop_head, prop_layers, spec_body
        cpu = lambda t: t.detach().cpu()  # noqa: E731
        cc = Coll(ops.coll.groups, dp=dp, cpu=True, g=g, world=world)
        b = batch()
        rid = next(iter(b.spec))
        d.ring_rid = rid
        ip, fp, meta = d._plan(b, rid)[-1]
        caps = [ops.caps[i] for i in d.cap_layers]
        kw = dict(dp=dp, N=d.n, eps=d.eps, kvh=d.kvh, D=d.D, mm=mm, world=world, mask_id=d.mask_id, window=d.window,
                  tq=d.tq)
        RK0, RV0, RP0 = [cpu(t) for t in d.RK], [cpu(t) for t in d.RV], cpu(d.RP)
        Lc = [{k: cpu(v) for k, v in W.items()} for W in d.Lw]
        kpc, vpc, knc = [W["k"] for W in Lc], [W["v"] for W in Lc], [W["kn"] for W in Lc]
        ipd, fpd = ip.to(dev), fp.to(dev)
        wn = {"fc": cpu(d.fc_s).float().norm().item(), "w1": cpu(d.w1).float().norm().item(),
              "w2": cpu(d.w2s).float().norm().item(), "q0": Lc[0]["q"].float().norm().item(),
              "out": cpu(ops.out).float().norm().item(), "emb": cpu(ops.emb).float().norm().item()}
        r = dict(min_weight_norm={k: round(-amax(-v), 3) for k, v in wn.items()})
        rk = dict(rimpl=d.ring_impl) if d.ring_impl != "torch" else {}  # (device: the drafter's; CPU: the einsums)
        od = cpu(d.r_spec(caps, ipd, fpd, pair, d.fc_s, d.hn_w, d.kp, d.vp, d.kn, d.Lw, d.norm_w, ops.emb, ops.vlo,
                          ops.out, d.w1, d.w2s, d.RK, d.RV, d.RP, ar=ops.coll.ar, ag=ops.coll.ag, **rk, **kw, **meta))
        oc = spec_body([cpu(c) for c in caps], ip, fp, cpu(pair), cpu(d.fc_s), cpu(d.hn_w), kpc, vpc, knc, Lc,
                       cpu(d.norm_w), cpu(ops.emb), cpu(ops.vlo), cpu(ops.out), cpu(d.w1), cpu(d.w2s), RK0, RV0, RP0,
                       ar=cc.ar, ag=cc.ag, **kw, **meta)
        r["fused_dev"], r["fused_cpu"] = od.tolist(), oc.tolist()
        r["fused_mismatch_ranks"] = int(_sum(float(not torch.equal(od, oc))))
        r["ring_k_maxdiff"] = round(amax(max((cpu(a).float() - b_.float()).abs().max().item()
                                             for a, b_ in zip(d.RK, RK0))), 4)
        r["ring_v_maxdiff"] = round(amax(max((cpu(a).float() - b_.float()).abs().max().item()
                                             for a, b_ in zip(d.RV, RV0))), 4)
        r["ring_p_mismatch"] = int(_sum(float(not torch.equal(cpu(d.RP), RP0))))
        if meta["mode"]:
            _, l_, h_ = d.r_parts
            km = {k: v for k, v in kw.items() if k not in ("world", "mask_id", "window", "tq")}
            xd, kgd, ed = l_(ipd, fpd, pair, d.Lw, ops.emb, ops.vlo, d.w1, d.RK, d.RV, d.RP, CH=meta["CH"],
                             S=meta["S"], mode=meta["mode"], world=world, mask_id=d.mask_id, window=d.window, tq=d.tq,
                             ar=ops.coll.ar, **rk, **km)
            xc, kgc, ec = prop_layers(ip, fp, cpu(pair), Lc, cpu(ops.emb), cpu(ops.vlo), cpu(d.w1), RK0, RV0, RP0,
                                      CH=meta["CH"], S=meta["S"], mode=meta["mode"], world=world, mask_id=d.mask_id,
                                      window=d.window, tq=d.tq, ar=cc.ar, **km)
            xd, kgd, ed = cpu(xd), cpu(kgd), cpu(ed)
            r["x_nan"] = int(_sum(float(torch.isnan(xd).any() or torch.isinf(xd).any())))
            r["x_rel"] = round(amax(((xd - xc).norm() / xc.norm().clamp_min(1e-6)).item()), 5)
            r["x_norm"] = [round(v, 2) for v in xc.norm(dim=-1).tolist()]
            r["e_rel"] = round(amax(((ed - ec).norm() / ec.norm().clamp_min(1e-6)).item()), 5)
            r["kg_mismatch_ranks"] = int(_sum(float(not torch.equal(kgd, kgc))))
            hk = dict(N=d.n, world=world, eps=d.eps, mm=mm, w1rep=d.w1_rep)
            hd = cpu(h_(xd.to(dev), kgd.to(dev), ed.to(dev), d.norm_w, ops.out, d.w1, d.w2s, ops.vlo, ag=ops.coll.ag,
                        **hk))
            hc = prop_head(xd, kgd, ed, cpu(d.norm_w), cpu(ops.out), cpu(d.w1), cpu(d.w2s), cpu(ops.vlo), ag=cc.ag,
                           **hk)
            r["head_dev"], r["head_cpu"] = hd.tolist(), hc.tolist()
            r["head_mismatch_ranks"] = int(_sum(float(not torch.equal(hd, hc))))
            # head variants (j338: device drafts [0, 0, d3]): j338's head, padding, carrying, per-step internals
            for tag, vk in (("j338", dict(align=0, carry=False)), ("a128_nocarry", dict(align=128, carry=False)),
                            ("a0_carry", dict(align=0, carry=True)), ("dbg_a0", dict(align=0, carry=False, dbg=True)),
                            ("dbg_a128", dict(align=128, carry=True, dbg=True))):
                try:
                    hv = cpu(h_(xd.to(dev), kgd.to(dev), ed.to(dev), d.norm_w, ops.out, d.w1, d.w2s, ops.vlo,
                                ag=ops.coll.ag, **hk, **vk))
                    hcv = prop_head(xd, kgd, ed, cpu(d.norm_w), cpu(ops.out), cpu(d.w1), cpu(d.w2s), cpu(ops.vlo),
                                    ag=cc.ag, **hk, **vk)
                    r[f"head_{tag}"] = dict(dev=hv.tolist(), cpu=hcv.tolist(),
                                            mismatch_ranks=int(_sum(float(not torch.equal(hv, hcv)))))
                except Exception as ex:  # noqa: BLE001
                    r[f"head_{tag}"] = {"error": repr(ex)[:300]}
        return r

    def queued_parts(d, pair, R: int = 30):
        """Device ms per call of each part (and the fused region) launched R times back to back on fixed inputs, one
        read-back at the end: no host plan / transfer / sync between calls, so the ranks' host skew is amortized.
        With the real collectives and with shape-preserving stand-ins (_NoColl): the difference is the part's
        collective time, the most a collective cut can save."""
        b = batch()
        rid = next(iter(b.spec))
        d.ring_rid = rid
        ip, fp, meta = d._plan(b, rid)[-1]
        ipd, fpd = ip.to(dev), fp.to(dev)
        caps = [ops.caps[i] for i in d.cap_layers]
        kw = dict(dp=dp, N=d.n, eps=d.eps, kvh=d.kvh, D=d.D, mm=mm)
        lk = dict(world=world, mask_id=d.mask_id, window=d.window, tq=d.tq)
        c_, l_, h_ = d.r_parts
        rk = dict(rimpl=d.ring_impl) if d.ring_impl != "torch" else {}
        out = {}
        for tag, co in (("coll", ops.coll), ("nocoll", _NoColl(lay))):
            def ctx():
                return c_(caps, ipd, fpd, d.fc_s, d.hn_w, d.kp, d.vp, d.kn, d.RK, d.RV, d.RP, CH=meta["CH"],
                          S=meta["S"], ag=co.ag, **kw)

            def layers():
                return l_(ipd, fpd, pair, d.Lw, ops.emb, ops.vlo, d.w1, d.RK, d.RV, d.RP, CH=meta["CH"], S=meta["S"],
                          mode=meta["mode"], ar=co.ar, **rk, **lk, **kw)
            xkg = layers()

            def head():
                return h_(xkg[0], xkg[1], xkg[2], d.norm_w, ops.out, d.w1, d.w2s, ops.vlo, N=d.n, world=world,
                          eps=d.eps, mm=mm, ag=co.ag, w1rep=d.w1_rep)

            def fused():
                return d.r_spec(caps, ipd, fpd, pair, d.fc_s, d.hn_w, d.kp, d.vp, d.kn, d.Lw, d.norm_w, ops.emb,
                                ops.vlo, ops.out, d.w1, d.w2s, d.RK, d.RV, d.RP, ar=co.ar, ag=co.ag, **rk, **lk,
                                **kw, **meta)
            for name, fn in (("ctx", ctx), ("layers", layers), ("head", head), ("fused", fused)):
                for _ in range(2):  # compile / warm
                    o = fn()
                    (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)[:1].cpu()
                hsync()
                t = time.perf_counter()
                for _ in range(R):
                    o = fn()
                (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)[:1].cpu()
                out[f"{name}_{tag}_ms"] = round(amax((time.perf_counter() - t) * 1e3 / R), 3)
        return out

    def batched(conf, n, window, kt, R: int = 30):
        """The BatchDrafter's fused region on a C32 verify step: B / dp rids per group, S = n + 1 rows each."""
        Bn = int(conf["batch"])
        S = n + 1
        d = BatchDrafter(ops, src, n=n, max_track=Bn, window=window, kt=kt)
        ops.dspark = d
        r_ = S * max(1, Bn // dp)                       # rows per DP group (C32 at 32 rids: 8 x 4 = 32)
        ops.caps = {i: torch.randn(r_, H, generator=gen).to(dev) for i in d.cap_layers}
        Ts = _bucket(r_)
        pair = torch.stack([torch.randn(world * dp * Ts, generator=gen),
                            torch.randint(0, V, (world * dp * Ts,), generator=gen).float()], dim=1).to(dev)

        def bat():
            step[0] += 1
            b = warm_batch_b(dict(kind="specb_verify", B=r_, ctx=args.ctx), step[0], dp, 2050, 64, cp=dp, n=n)
            ops.samp = {gg: [s_ for s_ in b.seqs if s_.group == gg] for gg in range(dp)}
            return b
        row = dict(config=conf, batch=Bn, rows_per_group=r_, window=window, ring_impl=d.ring_impl, RS=d.RS, S=S,
                   ctx=args.ctx, hbm_max_gib=hbm())
        log("batched drafter loaded", json.dumps(dict(batch=Bn, window=window, hbm_max_gib=row["hbm_max_gib"])))
        for _ in range(2):  # compile / load, warm
            h = d.launch(None, bat(), None, pair)
            h[1].reshape(-1)[:1].cpu()
        if args.synced:
            times.clear()
            ops.profile = True
            plan0 = d._plan_b

            def plan_aligned(*a, **k):  # (as the C1 rows: all ranks leave the host plan together)
                out = plan0(*a, **k)
                hsync()
                return out
            d._plan_b = plan_aligned
            for _ in range(args.iters):
                d.launch(None, bat(), None, pair)
            d._plan_b = plan0
            ops.profile = False
            for k, v in times.items():
                row[k + "_ms"] = round(statistics.median(v), 3)
            st = []
            for _ in range(args.iters):
                hsync()
                t = time.perf_counter()
                h = d.launch(None, bat(), None, pair)
                h[1].cpu()
                st.append((time.perf_counter() - t) * 1e3)
            row["fused_unsynced_ms"] = round(statistics.median(st), 3)
            row["host"] = {k: round(v, 3) for k, v in d._t.items()}
        if args.queued:  # the plan fixed (no host plan between launches), R launches back to back, one read-back
            b0 = bat()
            fixed = d._plan_b(b0)
            plan0, coll0 = d._plan_b, ops.coll
            d._plan_b = lambda b_: fixed
            q = {}
            for tag, co in (("coll", coll0), ("nocoll", _NoColl(lay))):
                ops.coll = co
                for _ in range(2):
                    d.launch(None, b0, None, pair)[1].reshape(-1)[:1].cpu()
                hsync()
                t = time.perf_counter()
                for _ in range(R):
                    h = d.launch(None, b0, None, pair)
                h[1].reshape(-1)[:1].cpu()
                q[f"fused_{tag}_ms"] = round(amax((time.perf_counter() - t) * 1e3 / R), 3)
            d._plan_b, ops.coll = plan0, coll0
            row["queued"] = q
            log("QUEUED", json.dumps(dict(config=conf, **q)))
        ops.dspark = None
        return row

    log("hbm before", hbm())
    res = dict(world=world, rows=[])
    if args.check:
        res["probes"] = probes()
        log("PROBES", json.dumps(res["probes"]))
    drafter = None
    step = [10_000]
    for conf in json.loads(args.configs):
        n, w1rep = int(conf.get("n", 3)), bool(conf.get("w1_rep", 0))
        window = int(conf.get("window", src.cfg["sliding_window"]))
        kt = int(conf.get("kt", 1))
        rimpl = str(conf.get("ring", os.environ.get("ERGO_DSPARK_RING", "torch")))
        if int(conf.get("batch", 0)) > 0:
            drafter = ops.dspark = None
            import gc
            gc.collect()
            res["rows"].append(batched(conf, n, window, kt))
            log("ROW", json.dumps(res["rows"][-1]))
            if rank == 0:
                with open(os.path.join(args.out, "bench_drafter.json"), "w") as f:
                    json.dump(res, f, indent=1)
            continue
        if drafter is None or drafter.n != n or drafter.w1_rep != w1rep:
            drafter = ops.dspark = None
            import gc
            gc.collect()
            drafter = Drafter(ops, src, n=n, window=window, w1_rep=w1rep, kt=kt)
            ops.dspark = drafter
            log("drafter loaded", json.dumps(dict(n=n, w1_rep=w1rep, hbm_max_gib=hbm())))
        elif drafter.window != window or drafter.kt != kt:
            drafter.resize(window, kt)
        drafter.ring_impl = rimpl
        drafter.ring_guard()
        rimpl = drafter.ring_impl
        S = min(n + 1, dp)
        R = int(args.rows)
        ops.caps = {i: torch.randn(R, H, generator=gen).to(dev) for i in drafter.cap_layers}
        Ts = 8
        pair = torch.stack([torch.randn(world * dp * Ts, generator=gen),
                            torch.randint(0, V, (world * dp * Ts,), generator=gen).float()], dim=1).to(dev)

        def batch():
            step[0] += 1
            b = bench_verify_batch(args.ctx, S, n, step[0], dp, 2050, 64, dp)
            ops.samp = {gg: [s for s in b.seqs if s.group == gg] for gg in range(dp)}
            return b

        row = dict(config=conf, window=window, kt=drafter.kt, ring_impl=rimpl, ring=drafter.ring + 1, S=S,
                   ctx=args.ctx, hbm_max_gib=hbm())
        for split in ((True, False) if args.synced else ()):
            drafter.split = split
            for _ in range(2):  # compile / load, warm
                h = drafter.launch(None, batch(), None, pair)
                h[1].reshape(-1)[:1].cpu()
            times.clear()
            ops.profile = True
            plan0 = drafter._plan

            def plan_aligned(*a, **k):  # all ranks leave the host plan together: the first collective region's synced
                out = plan0(*a, **k)    # time is then the device's, not the ranks' host skew (j340: ctx 18-24 ms with
                hsync()                 # plan_ms 11-38 ms on a contended host, against 2.4 ms in the engine, j338)
                return out
            drafter._plan = plan_aligned
            for _ in range(args.iters):
                drafter.launch(None, batch(), None, pair)
            drafter._plan = plan0
            ops.profile = False
            for k, v in times.items():
                row[k + "_ms"] = round(statistics.median(v), 3)
            if not split:  # unsynced: plan + launch + read-back of the fused region (as the engine step sees it)
                st = []
                for _ in range(args.iters):
                    hsync()
                    t = time.perf_counter()
                    h = drafter.launch(None, batch(), None, pair)
                    h[1].cpu()
                    st.append((time.perf_counter() - t) * 1e3)
                row["fused_unsynced_ms"] = round(statistics.median(st), 3)
                row["host"] = {k: round(v, 3) for k, v in drafter._t.items()}
        if args.queued:
            row["queued"] = queued_parts(drafter, pair)
            log("QUEUED", json.dumps(dict(config=conf, **row["queued"])))
        if args.check:
            try:
                torch.set_num_threads(4)
                row["check"] = check(drafter, pair)
                torch.set_num_threads(1)
            except Exception as ex:  # noqa: BLE001 (report, keep the timings)
                row["check"] = {"error": repr(ex)[:500]}
            log("CHECK", json.dumps(dict(config=conf, **row["check"])))
        res["rows"].append(row)
        log("ROW", json.dumps({k: v for k, v in row.items() if k != "check"}))
        if rank == 0:
            with open(os.path.join(args.out, "bench_drafter.json"), "w") as f:
                json.dump(res, f, indent=1)
    hsync()
    log("done")


def _compiler():
    import torch
    from libtorch_neuronx_lite.compile.native_backend import register
    be = register()
    return lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--layout", default="v1cp-c32")
    ap.add_argument("--configs", default='[{"window": 32768}, {"window": 4096}, {"window": 2048}, {"window": 1024}]')
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--rows", type=int, default=8, help="target rows per DP group (caps)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--check", action="store_true", help="device vs CPU-eager correctness of one step + coll probes")
    ap.add_argument("--queued", action="store_true", help="per-part device ms, queued, with / without collectives")
    ap.add_argument("--no-sync", dest="synced", action="store_false", help="skip the synced per-region loops")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench_drafter"))
    args = ap.parse_args(argv)
    if args.cpu:
        cores = list(range(args.world))
    else:
        from merlin.serving.ergo.neuron.engine import bringup as B
        vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
        allc = sorted(int(c) for c in vis.split(",") if c.strip()) or list(range(64))
        lay = B._layout(args.world, args.layout)
        cores = [allc[lay.rank_to_core(r)] for r in range(args.world)]
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, cores, port, args)) for r in range(args.world)]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode:
                    for q in procs:
                        q.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
