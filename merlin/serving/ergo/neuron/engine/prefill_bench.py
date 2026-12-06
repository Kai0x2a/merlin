"""Seed prefill speed on device: one full-model load, a cold prompt prefilled to a long prior, then chunk batches at
that prior replayed under several engine configs (per-layer / block regions, MoE torch / NKI) and chunk sizes.

    python -m merlin.serving.ergo.neuron.engine.prefill_bench --world 64 --layout v1cp-c32 --weights shards:<dir> \\
        --prior 300000 --chunks 1024,2048,4096 --configs '[{}, {"block_prefill": 16}, {"sp": true, "block_prefill": 16},
        {"moe_prefill": "nki"}]' --out DIR

1. rank 0's scheduler takes one request of prior + max(chunks) random tokens and prefills the first `prior` tokens in
   `--build-chunk` steps (cold-prefill tok/s of the build is recorded too);
2. for each chunk size c the scheduler is asked for the next step with prefill_chunk = c (not completed, so the state
   stays at the prior): one StepBatch per c;
3. for each config (engine options set on every rank, `block_prefill` back to 1 unless given; `moe_prefill=nki` /
   `moe_impl=nki` free the torch experts, so they go last; bench keys: "sp": true = sequence-parallel batches (the
   scheduler's sp_prefill: one piece of up to c tokens per DP group, `--sp-chunks`), "cp_flat_pages": N = the CP
   prefill flat-kernel chunk (cp_attn.FLAT_PAGES)), each chunk batch is replayed: unsynced step times (tok/s over the
   batch's rows) and, once, synced per-region times (the breakdown: region name -> calls per step, median ms); rank
   0's last row (position, hidden) is compared with the first earlier result at the same position (rel. L2).
With `--build-sp` the prior is built sequence-parallel (helpers' local windows exist at the prior, so SP replays are
exact); otherwise SP replays at the prior run with empty helper windows (timing only, the local layers' first 511
keys of pieces > 0 missing on other groups).
0. (`--cold N`) per `--cold-configs` entry: a fresh scheduler, one cold N-token prompt prefilled to its end in
   `--build-chunk` (or "chunk") steps per group ("sp": true = sequence-parallel from position 0, exact): steady
   tok/s from the 2nd step, the first token (compared across configs);
Writes DIR/prefill_bench.json (rank 0).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import socket
import statistics
import sys
import time
from dataclasses import replace

from . import bringup as B


BENCH_KEYS = ("sp", "chunk", "cp_flat_pages", "moe_red_bf16", "moe_planes_bf16")  # config keys the bench handles (not engine options)


def _cpu_setup(rank: int, world: int):
    """--cpu: the tiny synthetic model on a tp x dp CP layout (gloo), as the multi-rank CPU tests (smoke test)."""
    import torch

    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.reference.config import tiny_config
    cfg = tiny_config(local_attention_window=512, num_hidden_layers=8, vocab_size=4096, num_attention_heads=8,
                      num_key_value_heads=2, head_dim=16, hidden_size=128)
    dp = 4
    lay = LayoutConfig(name="cpu-cp", replicas=1, attn_tp=world // dp, attn_dp=dp, moe_ep=world, dense_tp=world,
                       lm_tp=world, cores=world, global_cp_over_dp=True)
    return cfg, lay, Synth(cfg, 3), torch.device("cpu")


def _rank(rank: int, cores: list, port: int, args) -> None:
    if not args.cpu:
        os.environ["NEURON_RT_NUM_CORES"] = "1"
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
        os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "8" if not args.cpu else "1")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    if not args.cpu:
        import libtorch_neuronx_lite  # noqa: F401
        torch.zeros(1, device="neuron:0").cpu()  # runtime before the weights fill host memory
    from merlin.serving.ergo.service.scheduler import Scheduler

    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights

    t0 = time.time()

    beat = [time.time()]
    from . import moe_kl as _mk
    red0 = bool(getattr(_mk, "DENSE_RED_BF16", False))

    def log(*a):
        beat[0] = time.time()
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


    if args.cpu:
        cfg, lay, w, dev = _cpu_setup(rank, len(cores))
    else:
        lay = B._layout(len(cores), args.layout)
        cfg, w, _ = rank_weights(B._weights_spec(args), lay, rank)
        dev = torch.device("neuron:0")
    g = lay.attn_coords(rank)[0]
    cp = (lay.attn_dp * (2 if lay.kv_split else 1)) if lay.global_cp_over_dp else 1  # global stripes (as cp_check /
    #   runner: the KV split doubles them); split gate kwargs below (j452: a 300k prior on v1cpsg8-c32 got a replicated
    #   id for page 2048 = the 256k gate -> stripes.check_page)
    skw = dict(split_from=lay.kv_split_from // 128, split_rep=lay.kv_split_rep_pages or None) if lay.kv_split else {}
    kw = dict(mm_dtype=torch.float32) if args.cpu else {}
    ops = NeuronOps(cfg, lay, rank, w, args.global_pages, args.local_pages, make_coll(lay, rank, cpu=args.cpu), dev,
                    log=lambda *a: None, **kw)
    if hasattr(w, "release"):
        w.release()
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    if rank == 0:  # engine step trace (as the service's ERGO_STEP_TRACE): find the step that hangs
        _fwd, trace = eng.forward, open(os.path.join(args.out, "steps.jsonl"), "a")

        def traced(b):
            trace.write(json.dumps(dict(t=round(time.time(), 3), step=b.step, kind=b.kind, at=res.get("_at"),
                                        seqs=[(s.rid, s.group, s.start, s.n) for s in b.seqs])) + "\n")
            trace.flush()
            t = time.time()
            o = _fwd(b)
            trace.write(json.dumps(dict(done=b.step, s=round(time.time() - t, 3))) + "\n")
            trace.flush()
            return o
        eng.forward = traced
    log("weights on device")
    chunks = [int(c) for c in args.chunks.split(",")]
    sp_chunks = [int(c) for c in args.sp_chunks.split(",") if c.strip()]
    tail = max(max(chunks), lay.attn_dp * max(sp_chunks or [0]))  # prompt = prior + tail
    prof = replace(B._profile(args.global_pages - 1, args.local_pages - 1), max_context=args.prior + tail + 8,
                   prefill_chunk=args.build_chunk, max_seqs=2, prefix_cache=False, sp_prefill=args.build_sp)
    res = dict(layout=lay.name, prior=args.prior, chunks=chunks, sp_chunks=sp_chunks, tail=tail,
               build_chunk=args.build_chunk, build_sp=args.build_sp, build_options=json.loads(args.build_options))
    beat[0] = time.time()
    if rank == 0 and args.watchdog_min > 0:  # a hang (e.g. j172's in-graph all_to_all setup) must not burn the job
        import threading

        def watch():
            while True:
                time.sleep(min(30.0, 30 * args.watchdog_min))
                if time.time() - beat[0] > 60 * args.watchdog_min:
                    print(f"WATCHDOG: no progress for {args.watchdog_min} min; last: {res.get('_at')}", flush=True)
                    res["watchdog"] = dict(minutes=args.watchdog_min, at=res.get("_at"))
                    try:
                        with open(os.path.join(args.out, "prefill_bench.json"), "w") as f:
                            json.dump(res, f, indent=1, default=lambda o: None)
                    finally:
                        os._exit(3)  # the launcher then terminates the other ranks

        threading.Thread(target=watch, daemon=True).start()
    for k, v in res["build_options"].items():
        ops.set_option(k, v)

    def dump():
        if rank == 0:
            with open(os.path.join(args.out, "prefill_bench.json"), "w") as f:
                json.dump(res, f, indent=1, default=lambda o: None)

    def bench_keys(conf):
        """Bench-only keys: "moe_red_bf16" = moe_kl.DENSE_RED_BF16 (nki2's [routed | shared] reduction in bf16; read
        per call, a new graph per value), default False."""
        from . import moe_kl
        if hasattr(moe_kl, "DENSE_RED_BF16"):
            moe_kl.DENSE_RED_BF16 = bool(conf.get("moe_red_bf16", red0))
        if hasattr(moe_kl, "DENSE_PLANES_BF16"):  # nki2's kernel token planes in bf16 (moe)
            moe_kl.DENSE_PLANES_BF16 = bool(conf.get("moe_planes_bf16", False))

    def fail(msg):
        """A device-side failure on one rank leaves the others waiting in a collective (j180: a NEFF failed to load on
        2 ranks, 62 waited): record, then exit at once; the launcher stops every rank (no watchdog wait)."""
        print(f"FAIL rank {rank} at {res.get('_at')}: {msg}", flush=True)
        res["failed"] = dict(rank=rank, at=res.get("_at"), error=msg)
        if rank == 0:
            dump()
        os._exit(5)

    def hbm_rec(label):
        """Device memory after a variant (j180: a NEFF failed to load, likely HBM exhausted by graph code / scratch /
        DMA rings on top of ~20.7 GiB of tensors): max and rank-0 total over the ranks (GiB) + rank 0's categories."""
        if args.cpu:
            return
        cat = B.hbm(cores[rank])
        tot = float(cat.get("total", sum(v for k, v in cat.items() if k != "peak")))  # (sysfs has total + peak)
        t = torch.tensor([tot])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        res.setdefault("hbm", []).append(dict(at=label, max_gib=round(float(t) / 2**30, 3),
                                              rank0_gib=round(tot / 2**30, 3),
                                              rank0={k: round(v / 2**30, 3) for k, v in cat.items()}))
        log(f"hbm {label}: max {float(t) / 2**30:.2f} GiB")

    def free_graphs(label):
        """--free-graphs: drop the compiled regions between variants (dynamo caches; NEFFs reload from the disk cache
        when a later variant needs them again); HBM recorded before / after."""
        if not args.free_graphs:
            return
        import gc

        hbm_rec(f"{label} before free")
        torch._dynamo.reset()
        if hasattr(ops, "_compile"):
            ops._compile()
        gc.collect()
        hbm_rec(f"{label} after free")

    def bcast(obj):
        o = [obj]
        dist.broadcast_object_list(o, src=0)
        return o[0]

    def chunk_batches(sizes, sp=False):
        """One StepBatch per chunk size at the current position, scheduled on a copy of the scheduler (the state
        stays put). sp: sequence-parallel pieces of up to c tokens per group (helper rings forced at the prior)."""
        out = {}
        for c in sizes:
            b = None
            if rank == 0:
                from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS, RING_PAGES
                s2 = copy.deepcopy(sched)
                s2.prof = replace(s2.prof, prefill_chunk=c, sp_prefill=sp)
                s2.lres = RING_PAGES + -(-c // PAGE_TOKENS) + 1
                s2.sp_lres = RING_PAGES + -(-s2.groups * c // PAGE_TOKENS) + 1
                r = s2.reqs[0]
                if sp and not r.sp_res:  # SP at a prior built per group: helper windows empty (timing only)
                    r.pos, saved = 0, r.pos
                    assert s2._sp_start(r)
                    r.pos = saved
                b = s2.schedule()
            out[c] = bcast(b)
        return out

    def breakdown(b, c):
        """Synced per-region times of one replay of batch b (current options) + its unsynced step time."""
        eng.forward(b)  # compile / warm
        t = time.perf_counter()
        eng.forward(b)
        step = time.perf_counter() - t
        ops.profile, ops.times = True, {}
        eng.forward(b)
        ops.profile = False
        regions = {n: dict(calls=len(v), median_ms=round(statistics.median(v), 3), total_ms=round(sum(v), 1))
                   for n, v in ops.times.items()}
        return dict(rows=b.rows(), step_ms=round(step * 1e3, 1), tok_per_s=round(c / step, 1), regions=regions,
                    synced_sum_ms=round(sum(r["total_ms"] for r in regions.values()), 1),
                    region_calls=sum(r["calls"] for r in regions.values()))

    def cold_phase(confs):
        """0) cold prompts (fresh scheduler each, prefilled to the end, the first token sampled): tok/s + token per
        config. Overwrites KV pages of the prior: run it first, or last (`--cold-last`)."""
        for conf in confs if args.cold else []:
            sp = bool(conf.get("sp"))
            bench_keys(conf)
            eo = dict({"block_prefill": 1}, **{k: v for k, v in conf.items() if k not in BENCH_KEYS})
            for k, v in eo.items():
                ops.set_option(k, v)
            e = dict(config=conf, tokens=args.cold)
            res["_at"] = f"cold {conf}"
            log("start", res["_at"])
            e["reps"] = []
            for rep in range(max(1, args.cold_repeat)):  # (the 1st pass also compiles: no warm-up here)
                cs = None
                if rank == 0:
                    cs = Scheduler(replace(prof, sp_prefill=sp, max_context=args.cold + 8,
                                           prefill_chunk=int(conf.get("chunk", args.build_chunk))), lay.attn_dp, cp=cp,
                                   **skw)
                    rr = random.Random(11)
                    cs.add(1, [rr.randrange(1000, min(250000, cfg.vocab_size)) for _ in range(args.cold)], 1,
                           ignore_eos=True)
                try:
                    n_steps, tok, t_c, first = 0, None, None, None
                    while True:
                        b = bcast(cs.schedule() if rank == 0 else None)
                        if b is None:
                            break
                        t = time.perf_counter()
                        out = eng.forward(b)
                        if first is None:
                            first = time.perf_counter() - t
                            t_c = time.perf_counter()  # steady state from the 2nd step (the 1st compiles)
                        n_steps += 1
                        if rank == 0:
                            for rid, tk, _ in cs.complete(b, out):
                                tok = tk
                            if n_steps == 1:
                                n_first = b.rows()
                    dt = time.perf_counter() - t_c
                    tps = round((args.cold - n_first) / dt, 1) if rank == 0 and dt > 0 else None
                    e["reps"].append(dict(tok_per_s=tps, total_s=round(first + dt, 1),
                                          ttft_tok_per_s=round(args.cold / (first + dt), 1)))
                    e.update(steps=n_steps, first_step_s=round(first, 1), total_s=round(first + dt, 1), token=tok,
                             tok_per_s=tps, ttft_tok_per_s=round(args.cold / (first + dt), 1), sp_prefills=cs.stats.get("sp_prefills", 0) if rank == 0 else None)
                except Exception as exc:  # noqa: BLE001
                    e["error"] = f"{type(exc).__name__}: {exc}"[:600]
                    res["cold"].append(e)
                    fail(e["error"])
            res["cold"].append(e)
            dump()  # (j242: a later variant's device failure lost the earlier cold results)
            log("cold", json.dumps(e))
            hbm_rec(f"cold {conf}")
            free_graphs(f"cold {conf}")
        dump()

    hbm_rec("weights loaded")
    res["cold"] = []
    first = json.loads(args.cold_first_configs) + ([] if args.cold_last else json.loads(args.cold_configs))
    cold_phase(first)
    for k, v in dict({"block_prefill": 1}, **res["build_options"]).items():
        ops.set_option(k, v)

    checkpoints = sorted(int(x) for x in args.priors.split(",") if x.strip() and int(x) < args.prior)
    res["checkpoints"] = {}
    # 1) build the prior (breakdowns of the default config at the intermediate checkpoints)
    sched = None
    if rank == 0:
        sched = Scheduler(prof, lay.attn_dp, cp=cp, **skw)
        rng = random.Random(7)
        sched.add(0, [rng.randrange(1000, min(250000, cfg.vocab_size)) for _ in range(args.prior + tail)], 1, ignore_eos=True)
    t_build, n_build, steps = time.time(), 0, 0
    while True:
        pos = bcast(sched.reqs[0].pos if rank == 0 else None)
        if checkpoints and pos >= checkpoints[0]:
            cpt = checkpoints.pop(0)
            res["checkpoints"][cpt] = {}
            for c, bb in chunk_batches(sorted({1024, max(chunks)}), sp=args.build_sp).items():
                try:
                    res["checkpoints"][cpt][c] = breakdown(bb, bb.rows())
                except Exception as exc:  # noqa: BLE001
                    res["checkpoints"][cpt][c] = dict(error=f"{type(exc).__name__}: {exc}"[:400])
                    fail(res["checkpoints"][cpt][c]["error"])
            log(f"checkpoint {cpt}: " + json.dumps({c: {k: v for k, v in e.items() if k != "regions"}
                                                     for c, e in res["checkpoints"][cpt].items()}))
            t_build, n_build = time.time(), 0
        b = None
        if rank == 0:
            if pos < args.prior:  # the last build step stops at the prior
                mult = lay.attn_dp if args.build_sp else 1
                if args.prior - pos < mult * args.build_chunk:
                    sched.prof = replace(sched.prof, prefill_chunk=-(-(args.prior - pos) // mult))
                b = sched.schedule()
        b = bcast(b)
        if b is None:
            break
        eng.forward(b)
        if rank == 0:
            sched.complete(b, {})
            n_build += b.rows()
        steps += 1
        if steps % 50 == 0:
            log(f"build: {n_build} tokens, {n_build / (time.time() - t_build):.0f} tok/s")
    res["build"] = dict(tokens=n_build, seconds=round(time.time() - t_build, 1),
                        tok_per_s=round(n_build / max(1e-9, time.time() - t_build), 1))
    log("build", res["build"])
    hbm_rec("build")
    dump()
    # 2) one batch per chunk size at the prior (not completed: the state stays at the prior)
    batches = {False: chunk_batches(chunks), True: chunk_batches(sp_chunks, sp=True) if sp_chunks else {}}
    from . import cp_attn as CPA
    flat0 = CPA.FLAT_PAGES
    seen = {}  # position -> (label, hidden) of the first result there
    # 3) configs x chunk sizes
    res["configs"] = []
    eng.keep_hidden = rank == 0
    for conf in json.loads(args.configs):
        sp = bool(conf.get("sp"))
        CPA.FLAT_PAGES = int(conf.get("cp_flat_pages", flat0))
        bench_keys(conf)
        eo = dict({"block_prefill": 1}, **{k: v for k, v in conf.items() if k not in BENCH_KEYS})
        res["_at"] = f"set options {eo}"
        log("start", res["_at"])
        for k, v in eo.items():
            ops.set_option(k, v)
        hbm_rec(f"options set {conf}")  # (moe: the torch experts must be gone after a moe_prefill conversion)
        entry = dict(config=conf, chunks={})
        res["configs"].append(entry)
        for c, b in batches[sp].items():
            res["_at"] = f"config {conf} chunk {c}"
            log("start", res["_at"])
            e = dict(rows=b.rows())
            try:
                t = time.perf_counter()
                toks = eng.forward(b)  # first call: compiles
                e["first_s"] = round(time.perf_counter() - t, 1)
                ts = []
                for _ in range(args.iters):
                    t = time.perf_counter()
                    toks = eng.forward(b)
                    ts.append(time.perf_counter() - t)
                med = statistics.median(ts)
                e.update(step_ms=round(med * 1e3, 1), tok_per_s=round(b.rows() / med, 1), tokens=toks)
                if eng.last_row is not None and rank == 0:
                    p_, h_ = eng.last_row
                    e["last_pos"], e["hidden_norm"] = p_, float(h_.norm())
                    if p_ in seen:
                        lab, h0 = seen[p_]
                        e["hidden_rel_vs"] = [lab, round(float((h_ - h0).norm() / h0.norm()), 5)]
                    else:
                        seen[p_] = (f"{json.dumps(conf)} c{c}", h_.clone())
                ops.profile, ops.times = True, {}
                eng.forward(b)
                ops.profile = False
                regions = {}
                for name, v in ops.times.items():
                    regions[name] = dict(calls=len(v), median_ms=round(statistics.median(v), 3),
                                         total_ms=round(sum(v), 1))
                e["regions"] = regions
                e["synced_sum_ms"] = round(sum(r["total_ms"] for r in regions.values()), 1)
                e["region_calls"] = sum(r["calls"] for r in regions.values())
            except Exception as exc:  # noqa: BLE001
                e["error"] = f"{type(exc).__name__}: {exc}"[:600]
                entry["chunks"][c] = e
                fail(e["error"])
            entry["chunks"][c] = e
            dump()
            log(f"{conf} chunk {c}: " + json.dumps({k: v for k, v in e.items() if k not in ("regions", "hidden")})[:300])
            hbm_rec(f"config {conf} chunk {c}")
        free_graphs(f"config {conf}")
        dump()
    if args.cold_last:
        cold_phase(json.loads(args.cold_configs))
    dist.all_reduce(torch.zeros(1))


def main(argv=None) -> None:
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--layout", default="v1cp-c32")
    ap.add_argument("--weights", default="")
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--global-pages", type=int, default=1800)
    ap.add_argument("--local-pages", type=int, default=128)
    ap.add_argument("--prior", type=int, default=300000)
    ap.add_argument("--build-chunk", type=int, default=1024)
    ap.add_argument("--priors", default="0,100000", help="intermediate checkpoints: breakdowns of the default config")
    ap.add_argument("--chunks", default="1024,2048,4096")
    ap.add_argument("--sp-chunks", default="1024,2048", help="per-group piece sizes of the SP configs")
    ap.add_argument("--configs", default='[{}, {"block_prefill": 16}, {"sp": true}, {"sp": true, "block_prefill": 16}]')
    ap.add_argument("--build-sp", action="store_true", help="build the prior sequence-parallel")
    ap.add_argument("--cpu", action="store_true", help="smoke test: tiny synthetic model, CPU ranks (gloo)")
    ap.add_argument("--watchdog-min", type=float, default=0, help="exit when nothing logged for this long (0 = off)")
    ap.add_argument("--cold-last", action="store_true", help="cold phase after the configs (with their MoE path)")
    ap.add_argument("--cold-first-configs", default="[]", help="cold configs run first even with --cold-last "
                    "(e.g. the torch seed before an nki config frees the torch experts)")
    ap.add_argument("--cold-repeat", type=int, default=2, help="cold runs per config (the last is reported; the "
                    "first compiles the context buckets: no warm-up in the bench)")
    ap.add_argument("--free-graphs", action="store_true", help="torch._dynamo.reset() between variants (HBM)")
    ap.add_argument("--cold", type=int, default=0, help="cold-prompt length of the cold phase (0 = none)")
    ap.add_argument("--cold-configs", default='[{}, {"block_prefill": 16}, {"sp": true}, {"sp": true, "block_prefill": 16}]')
    ap.add_argument("--build-options", default="{}", help="engine options during the build (JSON)")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/prefill_bench"))
    args = ap.parse_args(argv)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    allc = sorted(int(c) for c in vis.split(",") if c.strip())
    if args.cpu:
        cores = list(range(args.world))
    else:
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
