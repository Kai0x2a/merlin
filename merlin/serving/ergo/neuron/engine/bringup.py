"""Truncated-engine bring-up on device: synthetic full-dims Ergo weights, the first L layers (default 4: dense layer 0
local, MoE 1-2 local, MoE 3 global), one SPMD rank per NeuronCore, the service scheduler on rank 0.

Device (inside an ergo-bringup job; cores from NEURON_RT_VISIBLE_CORES, first --world of them):
    python -m merlin.serving.ergo.neuron.engine.bringup device --world 8 --out $VIBESYS_ARTIFACTS_DIR
  -> out/run.pkl (every StepBatch, the device tokens and final hidden states of sampled rows), out/timing.json
     (per-region synced ms per step kind, unsynced step ms of repeated decode / prefill steps), out/rank*.log
CPU reference (host docker, no device): replays the same batches through ErgoEngine + RefOps (the reference math in
fp32 on the same synthetic weights) and compares tokens and hidden states:
    python -m merlin.serving.ergo.neuron.engine.bringup ref --run out/run.pkl --out out
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import socket
import sys
import time
from dataclasses import replace

WORKLOAD = dict(prompts=[700, 100, 1300], max_tokens=6, seed=1)


def _cfg(layers: int):
    from merlin.serving.ergo.reference.config import ErgoConfig

    return ErgoConfig(num_hidden_layers=layers)


def _layout(world: int, preset: str = ""):
    from .layout import PRESETS, LayoutConfig

    if preset:
        lay = LayoutConfig.from_json(preset) if preset.endswith(".json") else PRESETS[preset]  # (a layout JSON: pool
        #   / split sizing experiments without a preset, e.g. scaffold's C32 KV-capacity load)
        assert lay.world == world, (preset, lay.world, world)
        return lay

    return LayoutConfig(name=f"bringup-tp{world}-ep{world}", replicas=1, attn_tp=world, attn_cp=1, attn_dp=1,
                        moe_ep=world, moe_tp=1, dense_tp=world, lm_tp=world, cores=world)


def _weights_spec(args) -> str:
    return getattr(args, "weights", "") or f"synth:{args.layers}:{args.seed}"


def _profile(gp: int, lp: int):
    from merlin.serving.ergo.service import settings as S

    return replace(S.PROFILES["STUB"], name="BRINGUP", global_pages=gp, local_pages=lp, max_seqs=4, prefill_chunk=1024,
                   max_decode_rows=8, max_context=8192, host_pages=0)


CHAT = [  # --chat: real prompts through the chat template, so a real-weights run's output can be read
    [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    [{"role": "user", "content": "Complete the Python function:\ndef fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\""}],
    [{"role": "user", "content": "Translate to German: The weather is nice today."}],
]


def _requests(sched, cfg, wl=WORKLOAD):
    if wl.get("chat"):
        from merlin.serving.ergo.config import meta_dir
        from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
        tok = ErgoTokenizer(meta_dir())
        for rid, msgs in enumerate(CHAT):
            sched.add(rid, tok.apply_chat_template(msgs), wl["max_tokens"], ignore_eos=True)
        return
    rng = random.Random(wl["seed"])
    for rid, n in enumerate(wl["prompts"]):
        sched.add(rid, [rng.randrange(1000, cfg.vocab_size) for _ in range(n)], wl["max_tokens"], ignore_eos=True)


def hbm(core: int) -> dict:
    """Driver-reported device memory (bytes) of logical NeuronCore `core` (LNC2: physical cores 2c, 2c+1 of device
    c // 4), by category (sysfs stats/memory_usage/device_mem/*)."""
    base = "/sys/class/neuron_device/neuron{}/neuron_core{}/stats/memory_usage/device_mem"
    d, p = core // 4, 2 * (core % 4)
    out = {}
    for ph in (p, p + 1):
        root = base.format(d, ph)
        try:
            names = os.listdir(root)
        except OSError:
            return {}
        for n in names:
            f = os.path.join(root, n, "total") if os.path.isdir(os.path.join(root, n)) else os.path.join(root, n)
            try:
                out[n] = out.get(n, 0) + int(open(f).read().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    return out


def tensor_bytes(ops) -> dict:
    import torch

    def tb(x):
        if isinstance(x, torch.Tensor):
            return x.numel() * x.element_size()
        if isinstance(x, dict):
            return sum(tb(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(tb(v) for v in x)
        return 0

    kv = sum(tb(v) for v in ops.pools.values())
    w = tb(ops.L) + tb([ops.emb, ops.out, ops.final_norm])
    return dict(weights=w, kv_pools=kv)


# ------------------------------------------------------------------------------------------------ device ranks
def _rank(rank: int, cores: list, port: int, args) -> None:
    if getattr(args, "chat", 0):  # (spawned processes re-import this module: set the workload here)
        WORKLOAD.update(chat=True, max_tokens=args.chat)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    log_f = open(os.path.join(args.out, f"rank{rank}.log"), "w")
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:7.1f}s r{rank}]", *a, flush=True, file=log_f if rank else sys.stdout)
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s r{rank}]", *a, flush=True, file=log_f)

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "8")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401

    # initialize the Neuron runtime (its pinned host DMA rings) BEFORE loading weights: j131 rank 63 failed NRT init
    # ("Failed to allocate HOST memory (4 MB): dma rings") after the other ranks' shard loads filled host memory
    torch.zeros(1, device="neuron:0").cpu()

    from merlin.serving.ergo.service.scheduler import Scheduler

    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights, verify_ops_weights

    lay = _layout(len(cores), args.layout)
    g = lay.attn_coords(rank)[0]
    cfg, synth, winfo = rank_weights(_weights_spec(args), lay, rank, log=log)  # synthetic or real shards (engine2)
    coll = make_coll(lay, rank)
    ops = NeuronOps(cfg, lay, rank, synth, args.global_pages, args.local_pages, coll, torch.device("neuron:0"),
                    profile=False, log=log)
    if winfo["kind"] == "shards":  # bit-exact sample of the device copies vs the CPU shards, then drop the CPU copies
        t = time.time()
        if hasattr(synth, "w"):  # (chunked loading keeps no full CPU copy to compare with)
            winfo["device_check"] = verify_ops_weights(ops, synth)
            log(f"weights device check: {json.dumps(winfo['device_check'])[:400]} ({time.time() - t:.1f} s)")
        synth.release()
        with open(os.path.join(args.out, f"weights_rank{rank}.json"), "w") as f:
            json.dump(winfo, f, indent=1)
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    eng.keep_hidden = rank == 0
    mem = dict(tensors=tensor_bytes(ops), after_load=hbm(cores[rank]))
    prof = _profile(args.global_pages - 1, args.local_pages - 1)  # the last page of each pool is scratch
    sched = Scheduler(prof, lay.attn_dp) if rank == 0 else None
    if rank == 0:
        _requests(sched, cfg)
    run, timing = [], {}

    def step(batch, label):
        t = time.time()
        toks = eng.forward(batch)
        dt = time.time() - t
        log(f"{label} step {batch.step} {batch.kind} rows {batch.rows()} -> {toks} ({dt:.2f} s)")
        return toks, dt

    # 1) functional run (first calls compile)
    while True:
        batch = sched.schedule() if rank == 0 else None
        obj = [batch]
        dist.broadcast_object_list(obj, src=0)
        batch = obj[0]
        if batch is None:
            break
        toks, dt = step(batch, "run")
        if rank == 0:
            run.append(dict(batch=batch, toks=toks, hidden=eng.last_hidden, wall_s=dt))
            sched.complete(batch, toks)
    mem["after_run"] = hbm(cores[rank])
    if rank == 0:
        with open(os.path.join(args.out, "run.pkl"), "wb") as f:
            pickle.dump(dict(workload=WORKLOAD, layers=args.layers, world=len(cores), seed=args.seed, run=run,
                             weights=_weights_spec(args)), f)
        log("functional run saved")
        if WORKLOAD.get("chat"):
            try:
                from merlin.serving.ergo.config import meta_dir
                from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
                tok = ErgoTokenizer(meta_dir())
                outs = {}
                for r in run:
                    for rid, t in r["toks"].items():
                        outs.setdefault(rid, []).append(t)
                texts = {rid: tok.decode(v) for rid, v in outs.items()}
                log("decoded outputs: " + json.dumps(texts, ensure_ascii=False))
                with open(os.path.join(args.out, "outputs.json"), "w") as f:
                    json.dump(dict(prompts=CHAT, tokens=outs, text=texts), f, indent=1, ensure_ascii=False)
            except Exception as exc:  # noqa: BLE001
                log(f"decode failed: {exc}")
    # 2) timing: replay one prefill batch and the last decode batch; synced per region, then unsynced whole steps
    obj = [[r["batch"] for r in run] if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    batches = obj[0]
    pre = next(b for b in batches if b.kind != "decode")
    dec = [b for b in batches if b.kind == "decode"][-1]
    for name, b in (("prefill", pre), ("decode", dec)):
        ops.profile, ops.times = True, {}
        for _ in range(args.iters):
            eng.forward(b)
        regions = {k: dict(n=len(v), median_ms=sorted(v)[len(v) // 2], per_step=len(v) // args.iters)
                   for k, v in ops.times.items()}
        ops.profile = False
        eng.forward(b)
        ts = []
        for _ in range(args.iters):
            t = time.perf_counter()
            eng.forward(b)  # returns after the head's all-gather result reached the host: the step is complete
            ts.append((time.perf_counter() - t) * 1e3)
        timing[name] = dict(rows=b.rows(), seqs=len(b.seqs), regions=regions, step_ms=sorted(ts)[len(ts) // 2],
                            step_ms_all=[round(t, 2) for t in ts])
        log(f"timing {name}: {json.dumps(timing[name])}")
    if rank == 0:
        with open(os.path.join(args.out, "timing.json"), "w") as f:
            json.dump(timing, f, indent=1)
    with open(os.path.join(args.out, f"hbm_rank{rank}_pre_sweep.json"), "w") as f:
        json.dump(dict(mem, before_sweep=hbm(cores[rank])), f, indent=1)
    # 3) sweep (weights stay resident): each config = engine options (every rank) + scheduler knobs (rank 0).
    #    Engine-only configs REPLAY the functional run's batches (teacher forced: the same fed tokens), so tokens and
    #    hidden states compare step by step; configs with scheduler knobs re-run the workload from a fresh scheduler.
    sweep = json.loads(args.sweep) if args.sweep else []
    results = []
    from merlin.serving.ergo.service.worker import SCHED_KNOBS
    for k, conf in enumerate(sweep):
        for key, v in conf.items():
            if key not in SCHED_KNOBS:
                ops.set_option(key, v)
        replay = not any(key in SCHED_KNOBS for key in conf)
        if rank == 0 and not replay:
            p2 = replace(prof, **{key: v for key, v in conf.items() if key in SCHED_KNOBS})
            sched = Scheduler(p2, lay.attn_dp)
            _requests(sched, cfg, WORKLOAD)
        steps = []
        j = 0
        while True:
            if replay:
                obj = [batches[j] if j < len(batches) else None]
            else:
                obj = [sched.schedule() if rank == 0 else None]
                dist.broadcast_object_list(obj, src=0)
            j += 1
            if obj[0] is None:
                break
            t = time.perf_counter()
            toks = eng.forward(obj[0])
            steps.append(dict(kind=obj[0].kind, rows=obj[0].rows(), ms=round((time.perf_counter() - t) * 1e3, 2),
                              toks={int(a): int(b) for a, b in toks.items()},
                              hidden=None if eng.last_hidden is None else eng.last_hidden.tolist()))
            if rank == 0 and not replay:
                sched.complete(obj[0], toks)
        results.append(dict(config=conf, steps=steps, total_ms=round(sum(x["ms"] for x in steps), 1)))
        if rank == 0 and run:  # vs the functional run (moe_impl torch): tokens and final-hidden relative error
            import torch as _t
            agree, n, worst = 0, 0, 0.0
            for st, r0 in zip(steps, run):
                for rid, tk in st["toks"].items():
                    n += 1
                    agree += r0["toks"].get(rid) == tk
                if st["hidden"] is not None and r0["hidden"] is not None:
                    hd, hr = _t.tensor(st["hidden"]), r0["hidden"]
                    if hd.shape == hr.shape:
                        worst = max(worst, float(((hd - hr).norm(dim=-1) / hr.norm(dim=-1)).max()))
            results[-1]["vs_functional"] = dict(token_agreement=f"{agree}/{n}", max_hidden_rel_err=worst,
                                                teacher_forced=replay)
            for st in steps:
                st.pop("hidden", None)
        log(f"sweep {k} {conf}: {results[-1]['total_ms']} ms over {len(steps)} steps "
            f"{json.dumps(results[-1].get('vs_functional', {}))}")
        if rank == 0:  # incremental: a later config that hangs in compilation keeps the earlier results
            with open(os.path.join(args.out, "sweep.json"), "w") as f:
                json.dump(results, f, indent=1)
    if rank == 0 and sweep:
        with open(os.path.join(args.out, "sweep.json"), "w") as f:
            json.dump(results, f, indent=1)
    mem["after_timing"] = hbm(cores[rank])
    t = mem["after_timing"].get("total", 0)
    mem["reserve_bytes"] = t - mem["tensors"]["weights"] - mem["tensors"]["kv_pools"] if t else None
    with open(os.path.join(args.out, f"hbm_rank{rank}.json"), "w") as f:
        json.dump(mem, f, indent=1)
    log(f"hbm: total {t / 2**30:.2f} GiB, weights {mem['tensors']['weights'] / 2**30:.2f}, kv "
        f"{mem['tensors']['kv_pools'] / 2**30:.2f}, reserve {(mem['reserve_bytes'] or 0) / 2**30:.2f} GiB; "
        f"{json.dumps(mem['after_timing'])}")
    if rank == 0:
        timing["meta"] = dict(layers=args.layers, world=len(cores), cores=cores,
                              layout=_layout(len(cores), args.layout).to_dict(),
                              note="v0 torch-op regions (no NKI kernels yet); MoE computes every local expert densely")
        with open(os.path.join(args.out, "timing.json"), "w") as f:
            json.dump(timing, f, indent=1)
    log("done")


def _probe_rank(rank: int, cores: list, port: int, args) -> None:
    """Decode-vs-prefill probe for one golden record position: A = prefill prompt + out[:pos-back], then `back` greedy
    decode steps (the engine's own tokens are recorded), B = prefill prompt + out[:pos] (one token). The per-layer
    residual-stream row that predicts out[pos] (and the attention output) is traced on rank 0 in both runs."""
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "8")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401
    torch.zeros(1, device="neuron:0").cpu()
    from merlin.serving.ergo.service.scheduler import Scheduler

    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights

    lay = _layout(len(cores), args.layout)
    g = lay.attn_coords(rank)[0]
    cfg, synth, _ = rank_weights(_weights_spec(args), lay, rank)
    ops = NeuronOps(cfg, lay, rank, synth, args.global_pages, args.local_pages, make_coll(lay, rank),
                    torch.device("neuron:0"), log=lambda *a: None)
    if hasattr(synth, "release"):
        synth.release()
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    rec = json.load(open(args.probe_record))
    P, out, pos, back = rec["prompt_ids"], rec["output_ids"], args.probe_pos, args.probe_back
    prof = _profile(args.global_pages - 1, args.local_pages - 1)
    res = {}
    for name, prompt, n in (("decode", P + out[:pos - back], back + 1), ("prefill", P + out[:pos], 1)):
        ops.reset()
        sched = Scheduler(prof, lay.attn_dp) if rank == 0 else None
        if rank == 0:
            sched.add(0, prompt, n, ignore_eos=True)
        toks, traces = [], []
        while True:
            obj = [sched.schedule() if rank == 0 else None]
            dist.broadcast_object_list(obj, src=0)
            b = obj[0]
            if b is None:
                break
            mine = [s for s in b.seqs if s.group == g]
            r = 0
            rows = []
            for s in mine:
                r += s.n
                if s.sample:
                    rows.append(r - 1)
            ops.trace, ops.trace_rows = [], rows
            t = eng.forward(b)
            if rank == 0:
                k = len(toks)  # teacher forcing: the decode run is fed the ORACLE's tokens (the engine's are recorded)
                forced = {0: out[pos - back + k]} if name == "decode" and 0 in t and pos - back + k < len(out) else t
                sched.complete(b, forced)
                toks.append(t.get(0))
                traces.append(ops.trace)
            ops.trace = None
        if rank == 0:
            res[name] = dict(tokens=toks, last=traces[-1])
    if rank == 0:
        import torch as _t
        rows = []
        for la, lb in zip(res["decode"]["last"], res["prefill"]["last"]):
            xa, xb, aa, ab = la["x"][0], lb["x"][0], la["a"][0], lb["a"][0]
            rows.append(dict(layer=la["layer"], kind="global" if cfg.is_global(la["layer"]) else "local",
                             x_rel=float((xa - xb).norm() / xb.norm()), attn_rel=float((aa - ab).norm() / ab.norm())))
        o = dict(record=args.probe_record, pos=pos, back=back, want=out[pos], decode_tokens=res["decode"]["tokens"],
                 prefill_tokens=res["prefill"]["tokens"], oracle_next=out[pos - back:pos + 1], layers=rows)
        with open(os.path.join(args.out, "probe.json"), "w") as f:
            json.dump(o, f, indent=1)
        print(json.dumps({k: v for k, v in o.items() if k != "layers"}), flush=True)
        for r_ in rows:
            print(json.dumps(r_), flush=True)
    dist.all_reduce(torch.zeros(1))


def device(args) -> int:
    import multiprocessing as mp


    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    cores = [int(c) for c in vis.split(",") if c.strip()] if "," in vis or vis.isdigit() else []
    if "-" in vis:
        a, b = vis.split("-")
        cores = list(range(int(a), int(b) + 1))
    cores = cores[:args.world]
    assert len(cores) == args.world, (vis, args.world)
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    target = _probe_rank if getattr(args, "probe_record", "") else _rank
    procs = [ctx.Process(target=target, args=(r, cores, port, args)) for r in range(len(cores))]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode != 0:
                    for q in procs:
                        q.terminate()
    return rc


# ------------------------------------------------------------------------------------------------ CPU reference
def ref(args) -> int:
    import torch

    from .model import ErgoEngine, KVPools, RefOps
    from .synth import Synth, reference_from_synth

    with open(args.run, "rb") as f:
        R = pickle.load(f)
    spec = R.get("weights") or f"synth:{R['layers']}:{R['seed']}"
    if spec.startswith("shards:"):  # real checkpoint: the reference over the MXFP4 oracle, truncated to the same layers
        from dataclasses import replace as _rep

        from merlin.serving.ergo.reference.config import ErgoConfig
        from merlin.serving.ergo.reference.experts import expert_source
        from merlin.serving.ergo.reference.model import ErgoReference
        from merlin.serving.ergo.reference.weights import Checkpoint

        from .weights import parse_spec

        n = len(parse_spec(spec)["layers"])
        cfg = _rep(ErgoConfig.from_model_dir(args.ref_model), num_hidden_layers=n)
        refm = ErgoReference(args.ref_model, cfg=cfg, layers=n,
                             experts=expert_source(args.ref_experts, Checkpoint(args.ref_model)))
    else:
        cfg = _cfg(R["layers"])
        refm = reference_from_synth(Synth(cfg, seed=R["seed"]))
    ngr = max([s.group for r in R["run"] for s in r["batch"].seqs] + [0]) + 1  # DP groups of the device run
    pools = {g: KVPools(cfg, args.global_pages, args.local_pages, cfg.num_key_value_heads, dtype=torch.float32)
             for g in range(ngr)}
    eng = ErgoEngine(cfg, _layout(1), RefOps(refm), pools, groups=list(range(ngr)))
    eng.keep_hidden = True
    rows, agree, n = [], 0, 0
    for r in R["run"]:
        t = time.time()
        toks = eng.forward(r["batch"])
        hd, hr = r["hidden"], eng.last_hidden
        samp = [s for s in r["batch"].seqs if s.sample]
        if hd is not None and hr is not None and ngr > 1:  # the device kept rank 0's group only: its rows of hr
            keep = [k for k, s in enumerate(samp) if s.group == 0]
            hr = hr[keep]
            samp_h = [samp[k] for k in keep]
        else:
            samp_h = samp
        rel = ((hd - hr).norm(dim=-1) / hr.norm(dim=-1)).tolist() if hd is not None and hr is not None else []
        rel_of = {s.rid: x for s, x in zip(samp_h, rel)}
        for s in samp:
            rel_i = rel_of.get(s.rid, float("nan"))
            d, c = r["toks"][s.rid], toks[s.rid]
            agree += d == c
            n += 1
            rows.append(dict(step=r["batch"].step, kind=r["batch"].kind, rid=s.rid, pos=s.end - 1, device=d, ref=c,
                             hidden_rel_err=round(rel_i, 5)))
        print(f"step {r['batch'].step} {r['batch'].kind}: device {r['toks']} ref {toks} rel {[round(x, 4) for x in rel]}"
              f" ({time.time() - t:.0f} s)", flush=True)
    res = dict(token_agreement=f"{agree}/{n}", max_hidden_rel_err=max([x["hidden_rel_err"] for x in rows
                                                                                  if x["hidden_rel_err"] == x["hidden_rel_err"]] or [None]),
               rows=rows)
    with open(os.path.join(args.out, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["device", "ref"])
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--probe-record", default="", help="device: decode-vs-prefill probe of a golden record (json)")
    ap.add_argument("--probe-pos", type=int, default=0)
    ap.add_argument("--probe-back", type=int, default=3)
    ap.add_argument("--chat", type=int, default=0, help="N > 0: the CHAT prompts, N output tokens each (decoded)")
    ap.add_argument("--layout", default="", help="a layout preset (e.g. v1lite-c32); default bringup-tp<world>")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--global-pages", type=int, default=64)
    ap.add_argument("--local-pages", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bringup"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--weights", default="", help="synth:<layers>:<seed> (default from --layers/--seed) or "
                    "shards:<shard_dir>[:<layers>] (real checkpoint, e.g. shards:/scratch/models/ergo/shards-bringup8:4)")
    ap.add_argument("--ref-model", default="/scratch/models/ergo/mxfp4", help="ref mode, real weights: checkpoint")
    ap.add_argument("--ref-experts", default="mxfp4", help="ref mode, real weights: mxfp4 | fp8file:<dir>")
    ap.add_argument("--sweep", default="", help='JSON list of configs, e.g. [{"prefill_chunk": 512}, {"mixed": true}]')
    args = ap.parse_args(argv)
    sys.exit(device(args) if args.mode == "device" else ref(args))


if __name__ == "__main__":
    main()
