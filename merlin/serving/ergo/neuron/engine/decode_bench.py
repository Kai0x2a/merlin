"""Decode-step breakdown on device (engine2): one full-model load, synthetic decode batches (warmup.make_batch: garbage
KV, timing only) at C1 / C32 shapes, replayed under several engine configs. Per (config, case, context):

  step_ms     unsynced step wall (median over --iters; every step ends with the greedy tokens on the host, so this is
              the step latency the service sees: TPOT minus scheduler / HTTP);
  regions     synced per-region times of one step (ops.profile: each region waited for; name -> calls, median, total
              ms per step) -> attention / moe / dense / embed+head / block shares; block=1 gives the per-kind split;
  gap_ms      step_ms - (synced sum): < 0 = pipelining the profile removes, > 0 = host / launch time outside regions.

Then (`--coll`) collective micro-regions at the same shapes (each collective alone, 1 and 8 chained calls per region;
slope = in-region cost, the 1-call time - slope = the region launch floor): MoE dispatch / combine (`gath` = all-gather
over attn_dp of [R, H] bf16; `red` = reduce-scatter over the world + all-gather over attn_tp of [dp R, 2H] fp32), the
attention o-proj all-reduce over attn_tp ([R, H] fp32), CP decode's all-gathers over global_cp and its all-to-all, and
an empty region (launch floor).

    python -m merlin.serving.ergo.neuron.engine.decode_bench --world 64 --layout v1cp-c32 --weights shards:<dir> --out DIR \\
        --configs '[{"block": 16}, {"block": 1}, {"block": 64, "cp_fixed_pages": 2048}, {"moe_impl": "nki"}]'
    python -m merlin.serving.ergo.neuron.engine.decode_bench --cpu --world 8 --out /tmp/db    # smoke test (tiny model, gloo)

Writes DIR/decode_bench.json (rank 0) and DIR/steps.jsonl (engine step trace).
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

from . import bringup as B

DEF_CASES = ('[{"name": "c1", "B": 1, "ng": 1, "ctx": [8192, 131072]},'
             ' {"name": "c32", "B": 8, "ng": 4, "ctx": [8192, 32768]},'
             ' {"name": "c1w", "B": 1, "ng": 1, "ctx": [8192]}]')
DEF_CONFIGS = ('[{"block": 1, "only": ["c1", "c32", "c1w"]}, {"block": 16, "only": ["c1", "c32"]},'
               ' {"block": 64, "cp_fixed_pages": 2048, "only": ["c1w"]},'
               ' {"moe_decode": "nki", "block": 1, "only": ["c1", "c32", "c1w"]},'
               ' {"moe_decode": "nki", "block": 16, "only": ["c1", "c32"]},'
               ' {"moe_decode": "nki", "block": 64, "cp_fixed_pages": 2048, "only": ["c1w"]}]')
KIND = (("attn_cp", "attention_global_cp"), ("attn_global", "attention_global"), ("attn_local", "attention_local"),
        ("attn", "attention"), ("ffn_moe", "moe"), ("moe", "moe"), ("ffn_dense", "dense"), ("embed", "embed_head"),
        ("head", "embed_head"), ("block", "block"))


def kind_of(name: str) -> str:
    return next((k for p, k in KIND if name.startswith(p)), "other")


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
        torch.zeros(1, device="neuron:0").cpu()
    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .warmup import case, make_batch
    from .weights import rank_weights

    t0 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    if args.cpu:
        from .prefill_bench import _cpu_setup
        cfg, lay, w, dev = _cpu_setup(rank, len(cores))
        if args.layout.endswith(".json"):  # smoke of a layout variant (e.g. a gated split: attn_tp 16, the KV
            lay = B._layout(len(cores), args.layout)  # split pairs ranks of 8 KV heads) on a tiny model that fits it
            if lay.attn_tp >= 16:
                from merlin.serving.ergo.reference.config import tiny_config
                from .synth import Synth
                cfg = tiny_config(local_attention_window=512, num_hidden_layers=8, vocab_size=4096,
                                  num_attention_heads=lay.attn_tp, num_key_value_heads=8, head_dim=8,
                                  num_experts=max(64, lay.moe_ep), hidden_size=128)
                w = Synth(cfg, 3)
    else:
        lay = B._layout(len(cores), args.layout)
        cfg, w, _ = rank_weights(B._weights_spec(args), lay, rank)
        dev = torch.device("neuron:0")
    g = lay.attn_coords(rank)[0]
    cp = lay.attn_dp if lay.global_cp_over_dp else 1
    kw = dict(mm_dtype=torch.float32) if args.cpu else {}
    ops = NeuronOps(cfg, lay, rank, w, args.global_pages, args.local_pages, make_coll(lay, rank, cpu=args.cpu), dev,
                    log=lambda *a: None, **kw)
    if hasattr(w, "release"):
        w.release()
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    res = dict(layout=lay.name, layers=cfg.num_hidden_layers, world=len(cores), runs=[], coll=[])
    at = {"v": None}
    if rank == 0:
        _fwd, trace = eng.forward, open(os.path.join(args.out, "steps.jsonl"), "a")

        def traced(b, **kw):
            trace.write(json.dumps(dict(t=round(time.time(), 3), step=b.step, kind=b.kind, at=at["v"],
                                        seqs=[(s.rid, s.group, s.start, s.n) for s in b.seqs])) + "\n")
            trace.flush()
            t = time.time()
            o = _fwd(b, **kw)
            trace.write(json.dumps(dict(done=b.step, s=round(time.time() - t, 3))) + "\n")
            trace.flush()
            return o
        eng.forward = traced
    log("weights on device")

    def dump():
        if rank == 0:
            with open(os.path.join(args.out, "decode_bench.json"), "w") as f:
                json.dump(res, f, indent=1, default=lambda o: None)

    def hbm():
        if args.cpu:
            return None
        cat = B.hbm(cores[rank])
        t = torch.tensor([float(cat.get("total", 0))])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return round(float(t) / 2**30, 3)

    cases = json.loads(args.cases)
    step_no = [1_000_000]

    def batch(c, ctx):
        step_no[0] += 1
        if "mix" in c:  # rows of different contexts in every group (e.g. one long + one short, as the fr gate)
            return mix_batch(c["mix"], step_no[0])
        b = make_batch(case("decode", c["B"], 1, ctx, c.get("ng", 0)), step_no[0], lay.attn_dp,
                       args.global_pages, args.local_pages, getattr(ops, "ns", cp))
        sm = getattr(ops, "smap", None)
        if sm is not None and sm.sp > 1 and 0 < sm.j0 < (1 << 59):  # gated split: make_batch's ids are plain
            for s_ in b.seqs:                                        # ns-striped; ids per StripeMap key instead
                s_.gpages = gated_pages(sm, len(s_.gpages), s_.rid)
        return b

    def mix_batch(ctxs, step):
        """Decode rows of contexts `ctxs` in every DP group, disjoint global / local pages per row (the pools'
        non-scratch pages split between the rows), every row's last token at position ctx - 1."""
        from .batch import PAGE_TOKENS as PG, SeqRows, StepBatch, window_first_page
        ns = getattr(ops, "ns", cp)
        gp, lp = args.global_pages - 1, args.local_pages - 1
        seqs, rid, gnext, lnext = [], 0, 0, 0
        for g in range(lay.attn_dp):
            for cx in ctxs:
                npg = -(-cx // PG)
                gpages = []
                for j in range(npg):  # page j on stripe j % ns, the stripe's next free local page
                    gpages.append(((gnext + j // ns) % gp) * ns + j % ns)
                gnext += -(-npg // ns)
                lbase = window_first_page(cx - 1)
                nl = (cx - 1) // PG - lbase + 1
                lpages = [(lnext + i) % lp for i in range(nl)]
                lnext += nl
                seqs.append(SeqRows(rid=rid, group=g, start=cx - 1, tokens=[3 + 7 * rid], gpages=gpages,
                                    lbase=lbase, lpages=lpages, sample=True))  # distinct token per row
                rid += 1
        return StepBatch(step=step, kind="decode", seqs=seqs, ops=[[] for _ in range(lay.attn_dp)])

    def kv_pages(sel=None):
        """Rank 0: per (layer, pool tensor, page) |sum| checksums of every KV pool (host copies)."""
        out = {}
        for i, pl in ops.pools.items():
            for j, t in enumerate(pl[:2]):
                h = t.detach().to("cpu", copy=True).float()
                out[(i, j)] = h.reshape(-1, 128, h[0].numel()).abs().sum((1, 2))
        return out

    def xprobe(spec):
        """Rank 0's hidden rows (group 0) after each layer (block=1) vs after each block (block=b), same batch, zeroed
        pools: the first block boundary where a block region diverges, per row (row 0 vs rows > 0)."""
        if spec.get("sp"):  # Tq = sp query rows per DP group, one request (an SP prefill step: pieces of sp rows in
            #   every group, the last ending at ctx; regions: block_prefill = the block) - the dspark S > 4 verify shape
            b = make_batch(case("sp_prefill", 1, int(spec["sp"]), int(spec.get("ctx", 8192))), 1, lay.attn_dp,
                           args.global_pages, args.local_pages, getattr(ops, "ns", cp))
            n0 = sum(s_.n for s_ in b.seqs if s_.group == 0)
        else:
            c = next(x for x in cases if x["name"] == spec["case"])
            b = batch(c, 0 if "mix" in c else int(c["ctx"][0]))  # (mix cases carry their own contexts)
            n0 = sum(1 for s_ in b.seqs if s_.group == 0)
        got = {}

        def run(block):
            rec = {}
            ops.reset()
            ops.set_option("block", block)
            if spec.get("sp"):
                ops.set_option("block_prefill", block)
            f_layer, f_block = ops.layer, ops.block

            cur = {"i": None}
            f_timed = ops._timed

            def timed_(name, fn, *a_, **k_):
                o_ = f_timed(name, fn, *a_, **k_)
                if rank == 0 and cur["i"] is not None and name.startswith("attn"):
                    rec[("a", cur["i"])] = ops.a_out[:n0].float().cpu()  # this layer's attention output rows
                return o_

            def lay_(i, x):
                cur["i"] = i
                y = f_layer(i, x)
                cur["i"] = None
                if rank == 0:
                    rec[i] = y[:n0].float().cpu()
                    d_ = ops.__dict__.get("_attn_dbg", {}).pop(i, None)
                    if d_ is not None:  # this layer's attention-core tensors (launch rows 0..n0-1)
                        for k_, v_ in d_.items():
                            rec[(k_, i)] = v_[:n0].float().cpu()
                return y

            def blk_(i0, nb_, x, embed_ids=None, head_step=None):
                ops.set_option("block_trace", 1)
                o = f_block(i0, nb_, x, embed_ids=embed_ids, head_step=head_step)
                ops.set_option("block_trace", 0)
                y = o[0] if isinstance(o, tuple) else o
                if rank == 0:
                    rec[min(i0 + nb_, cfg.num_hidden_layers) - 1] = y[:n0].float().cpu()
                    lays, ta, tx, loc, tdbg = ops.__dict__.pop("_btrace")
                    for j, i in enumerate(lays):
                        rec[i] = tx[j][:n0].float().cpu()
                        rec[("a", i)] = ta[j][:n0].float().cpu()
                    for k_, v_ in tdbg.items():
                        for j, i in enumerate(loc):
                            rec[(k_, i)] = v_[j][:n0].float().cpu()
                return o
            f_embed = ops.embed

            def emb_(ids, R_):
                y = f_embed(ids, R_)
                if rank == 0:
                    rec[-1] = y[:n0].float().cpu()  # (-1: the embedding, when it runs as its own region)
                return y
            ops.layer, ops.block, ops.embed, ops._timed = lay_, blk_, emb_, timed_
            try:
                toks = eng.forward(b)
            finally:
                ops.layer, ops.block, ops.embed = f_layer, f_block, f_embed
                ops.__dict__.pop("_timed", None)
                if ops._timed is not f_timed:
                    ops._timed = f_timed
            if rank == 0:  # the pools after the step (zeroed before it): every layer's K / V at this step's host-built
                #            write slots (pK / pV), the host write slots (hsw), whole-pool checksums (psum: a write
                #            that landed elsewhere); per run, so block vs per-layer splits offsets from ordering
                try:
                    ix0 = ops._dev_launches()[0]["idx"]
                    for i in range(cfg.num_hidden_layers):
                        kind = ops.L[i]["kind"]
                        Kp, Vp = ops.pools[i][0], ops.pools[i][1]
                        sw = ix0["cp"]["wslot"] if kind != "local" and ops.cp > 1 else ix0[kind][5]
                        rec[("pK", i)] = Kp.index_select(0, sw).float().reshape(sw.shape[0], -1).cpu()
                        rec[("pV", i)] = Vp.index_select(0, sw).float().reshape(sw.shape[0], -1).cpu()
                        rec[("hsw", i)] = sw.float()[:, None].cpu() + 1.0
                        rec[("psum", i)] = torch.stack([torch.sum(Kp, dtype=torch.float32),
                                                        torch.sum(Vp, dtype=torch.float32)])[None].cpu()
                except Exception as e:  # noqa: BLE001
                    log("xprobe pool record failed", repr(e)[:300])
            return rec, toks
        ops.set_option("attn_dbg", 1)
        ref, tref = run(1)
        ops.set_option("attn_dbg", 0)
        out = dict(spec=spec, rows=n0)
        for nb_ in spec.get("blocks", [2, 4, 16]):
            for k_, v_ in spec.get("options", {}).items():
                ops.set_option(k_, v_)
            rec, toks = run(int(nb_))
            rows = {}
            for i in sorted(rec, key=lambda k: (k[1], 0) if isinstance(k, tuple) else (k, 1)):
                if i in ref and rank == 0:
                    d = (rec[i] - ref[i]).norm(dim=-1) / ref[i].norm(dim=-1).clamp_min(1e-30)
                    rows[f"{i[0]}{i[1]}" if isinstance(i, tuple) else str(i)] = [round(float(v), 4) for v in d]
            out[f"block{nb_}"] = dict(rel_by_layer=rows, tokens_equal=toks == tref)
        ops.set_option("block", 1)
        ops.set_option("block_prefill", 1)
        res.setdefault("xprobe", []).append(out)
        log("xprobe", json.dumps(out, default=str)[:4000])
        dump()

    def kvprobe(spec):
        """(a) N block-B steps then one block-1 step on the SAME pools vs N + 1 block-1 steps (both from zeroed pools):
        KV left behind by the block steps is read by the last step; (b) rank 0's KV pages changed by ONE block-B step
        beyond the pages holding the step's own write slots (only those may change)."""
        c, nb, n = next(x for x in cases if x["name"] == spec["case"]), int(spec["block"]), int(spec.get("steps", 4))
        b = batch(c, 0)
        res_ = dict(spec=spec)

        def steps(block, k):
            ops.set_option("block", block)
            for _ in range(k):
                eng.forward(b)

        def last():
            ops.set_option("block", 1)
            eng.keep_hidden = rank == 0
            t_ = eng.forward(b)
            h_ = eng.last_hidden
            eng.keep_hidden = False
            return t_, h_
        ops.reset()
        steps(1, n)
        t_ref, h_ref = last()
        ops.reset()
        steps(nb, n)
        t_b, h_b = last()
        res_["a"] = dict(tokens_equal=t_b == t_ref, tokens_ref=t_ref, tokens=t_b)
        if h_ref is not None and h_b is not None:
            res_["a"]["hidden_rel"] = round(float((h_b - h_ref).norm() / h_ref.norm().clamp_min(1e-30)), 5)
        ops.reset()
        steps(1, 1)
        before = kv_pages() if rank == 0 else None
        ops.set_option("block", nb)
        eng.forward(b)
        if rank == 0:
            after = kv_pages()
            ln = ops.launches[-1]["idx"]
            wl = {int(x) // 128 for x in ln["local"][5].reshape(-1).tolist()}
            wg = {int(x) // 128 for x in ln["cp"]["wslot"].reshape(-1).tolist()} if "cp" in ln else set()
            bad = []
            for (i, j), v in after.items():
                ch = (v != before[(i, j)]).nonzero().reshape(-1).tolist()
                allowed = wg if ops.L[i]["kind"] == "global" else wl
                extra = [p for p in ch if p not in allowed]
                if extra:
                    bad.append(dict(layer=i, kind=ops.L[i]["kind"], kv="KV"[j], pages=extra[:8], n=len(extra)))
            res_["b"] = dict(unexpected=len(bad), first=bad[:12], write_pages_local=sorted(wl)[:16],
                             write_pages_global=sorted(wg)[:16])
        ops.set_option("block", 1)
        res.setdefault("kvprobe", []).append(res_)
        log("kvprobe", json.dumps(res_, default=str)[:3000])
        dump()

    hacc = {}

    def timed_host(name, fn):
        def w(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                hacc[name] = hacc.get(name, 0.0) + (time.perf_counter() - t) * 1e3
        return w
    # unsynced step = begin (host indices: scheduler-side plan, CP index, page tables) + launch calls (Python +
    # submit; the device runs behind) + head_all (sampling: waits for the device to finish, then argmax readback)
    ops.begin = timed_host("begin", ops.begin)
    ops.block = timed_host("launch_block", ops.block)
    ops.embed = timed_host("launch_embed", ops.embed)
    ops.layer = timed_host("launch_layer", ops.layer)
    ops.head_all = timed_host("head_all_wait", ops.head_all)
    seen = {}  # (case, ctx) -> (config, tokens, rank 0's sampled hidden) of the first config (the reference)

    def check(c, ctx, conf):
        """Tokens / hidden of one step on zeroed pools (deterministic: ops.reset), vs the first config's."""
        ops.reset()
        eng.keep_hidden = rank == 0
        toks = eng.forward(batch(c, ctx))
        h = eng.last_hidden
        eng.keep_hidden = False
        key = (c["name"], ctx)
        if key not in seen:
            seen[key] = (conf, toks, h)
            return dict(ref=True, tokens=toks)
        conf0, toks0, h0 = seen[key]
        out = dict(vs=conf0, tokens_equal=toks == toks0, tokens=toks)
        if h is not None and h0 is not None and h0.shape == h.shape:
            out["hidden_rel"] = round(float((h - h0).norm() / h0.norm().clamp_min(1e-30)), 5)
        return out

    def headroom(label):
        """Largest device tensor each rank can still allocate (binary search, 32 MiB steps, up to --headroom-max-gib)
        with every graph loaded so far: the measured pool edge (j209: v1cpsg-c32 at 3600 / 3800 global pages failed
        to load a prefill NEFF, Allocation Failure; hbm_budget assumed 24 GiB - 1.57 reserve - 0.5 margin)."""
        import gc
        step = 32 << 20
        lo, hi = 0, int(args.headroom_max_gib * (1 << 30)) // step
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                t = torch.zeros(mid * step, dtype=torch.uint8, device=dev)
                t.reshape(-1)[:1].cpu()
                del t
                gc.collect()
                lo = mid
            except Exception:  # noqa: BLE001  (allocation failure)
                gc.collect()
                hi = mid - 1
        mine = lo * step / 2**30
        t = torch.tensor([mine])
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        rec = dict(at=label, min_free_gib=round(float(t), 3), rank0_free_gib=round(mine, 3),
                   rank0_hbm={k: round(v / 2**30, 3) for k, v in (B.hbm(cores[rank]) if not args.cpu else {}).items()},
                   hbm_max_gib=hbm())
        res.setdefault("headroom", []).append(rec)
        log("headroom", json.dumps(rec))
        dump()

    def dspark_rows(c, ctx, conf):
        """dspark (bench key "dspark": {"n": N, "S": [2, 3, 4], "dir": <drafter>}): verify steps of S tokens of one
        request, piece t in DP group t (ergo/dspark/drafter.bench_verify_batch), each step = the target block regions
        + the drafter (context write + N-draft proposal: `dspark_after_step` host ms, synchronous). Same contention
        guard as the plain rows. "ahead": 1 also times the pipelined verify loop (row["ahead"]["step_ms"])."""
        from merlin.serving.ergo.dspark.drafter import bench_verify_batch
        spec = conf["dspark"]
        for S in spec.get("S", [2, 3, 4]):
            def vb():
                step_no[0] += 1
                return bench_verify_batch(ctx, int(S), ops.dspark.n, step_no[0], lay.attn_dp, args.global_pages,
                                          args.local_pages, getattr(ops, "ns", cp))
            at["v"] = f"dspark S{S} {c['name']} ctx {ctx}"
            t = time.perf_counter()
            eng.forward(vb())  # compile / load
            first = time.perf_counter() - t
            eng.forward(vb())
            attempts = []
            for att_ in range(1 + max(0, args.retry)):
                st, host = [], {}
                ops.dspark.timing.clear()
                for _ in range(args.iters):
                    b = vb()
                    hacc.clear()
                    t = time.perf_counter()
                    eng.forward(b)
                    st.append((time.perf_counter() - t) * 1e3)
                    for k, v in hacc.items():
                        host.setdefault(k, []).append(v)
                    for k, v in (ops.dspark.timing[-1] if ops.dspark.timing else {}).items():
                        host.setdefault("dspark." + k, []).append(v)
                lb = statistics.median(host["launch_block"]) if host.get("launch_block") else 0.0
                attempts.append(dict(step_ms=round(statistics.median(st), 2), launch_block_ms=round(lb, 2)))
                again = [bool(args.contam_ms) and lb > args.contam_ms and att_ < args.retry]
                dist.broadcast_object_list(again, src=0)
                if not again[0]:
                    break
                log("contaminated dspark sample (launch_block %.1f ms): again" % lb)
            ops.profile, ops.times = True, {}  # one synced step: per-region device ms (dspark_spec = the drafter)
            eng.forward(vb())
            ops.profile = False
            regions = {n: round(sum(v), 3) for n, v in ops.times.items()}
            row = dict(config=conf, case=c["name"], ctx=ctx, dspark_S=int(S), first_s=round(first, 1), regions=regions,
                       step_ms=round(statistics.median(st), 2), step_p90_ms=round(sorted(st)[int(0.9 * (len(st) - 1))], 2),
                       host_ms={k: round(statistics.median(v), 2) for k, v in host.items()}, attempts=attempts,
                       drafter_stats=dict(ops.dspark.stats), hbm_max_gib=hbm())
            if spec.get("ahead"):  # pipelined verify (INTERFACES "Pipelined DSPARK verify"): the ahead verify step N+1
                #   (positions / ids / k-variant indices from N's drafter output on device) launched before N is read
                def ab(prev):
                    step_no[0] += 1
                    return bench_verify_batch(ctx, int(S), ops.dspark.n, step_no[0], lay.attn_dp, args.global_pages,
                                              args.local_pages, getattr(ops, "ns", cp), feed=prev.step)
                b0 = vb()
                pend = eng.forward(b0, sync=False)
                t = time.perf_counter()
                b1 = ab(b0)
                nxt = eng.forward(b1, feed=pend, sync=False)  # (compiles / loads the ahead graphs)
                pend.result()
                pend, pb = nxt, b1
                first_a = time.perf_counter() - t
                for _ in range(2):
                    b1 = ab(pb)
                    nxt = eng.forward(b1, feed=pend, sync=False)
                    pend.result()
                    pend, pb = nxt, b1
                t = time.perf_counter()
                ah = {}  # per-step host split (engine2): the ahead launch (begin / blocks / drafter) and N's read-back
                for _ in range(args.iters):
                    b1 = ab(pb)
                    hacc.clear()
                    ops.__dict__["_bprof"] = {}
                    t1 = time.perf_counter()
                    nxt = eng.forward(b1, feed=pend, sync=False)
                    t2 = time.perf_counter()
                    pend.result()
                    t3 = time.perf_counter()
                    for k, v in list(hacc.items()) + [("begin." + k, v) for k, v in ops.__dict__.pop("_bprof").items()] \
                            + [("dspark." + k, v) for k, v in ops.dspark._t.items()] \
                            + [("forward_ahead", (t2 - t1) * 1e3), ("result_prev", (t3 - t2) * 1e3)]:
                        ah.setdefault(k, []).append(v)
                    pend, pb = nxt, b1
                pend.result()
                row["ahead"] = dict(step_ms=round((time.perf_counter() - t) * 1e3 / args.iters, 2),
                                    first_s=round(first_a, 1), feed=dict(getattr(eng, "feed_stats", {})),
                                    host_ms={k: round(statistics.median(v), 2) for k, v in ah.items()})
            res.setdefault("dspark", []).append(row)
            log("dspark", json.dumps({k: row.get(k) for k in ("case", "ctx", "dspark_S", "first_s", "step_ms",
                                                              "step_p90_ms", "host_ms", "regions", "hbm_max_gib",
                                                              "ahead")}))
            dump()

    for conf in json.loads(args.configs):
        if conf.get("headroom"):  # bench key: the allocation probe at this point of the config list
            headroom(str(conf.get("headroom")))
            continue
        if conf.get("xprobe"):  # bench key: per-layer vs per-block hidden rows (see xprobe)
            from . import neuron_ops as _NO
            _NO.DECODE_ROWS = tuple(int(x) for x in conf.get("decode_rows", (1, 8, 64, 256, 1024)))
            _NO.DECODE_ATTN_ROWS = tuple(int(x) for x in conf["attn_rows"]) if conf.get("attn_rows") else None
            for k, v in conf.items():
                if k not in ("xprobe", "only") and k in ops.OPTIONS:
                    ops.set_option(k, v)
            xprobe(conf["xprobe"])
            continue
        if conf.get("kvprobe"):  # bench key: KV-pool corruption vs per-step compute error (see kvprobe)
            for k, v in conf.items():
                if k not in ("kvprobe", "only") and k in ops.OPTIONS:
                    ops.set_option(k, v)
            kvprobe(conf["kvprobe"])
            continue
        ops.set_option("block", 1)
        ops.set_option("cp_fixed_pages", 0)
        if any(conf.get(k) in ("nki", "nki1", "nki2") for k in ("moe_decode", "moe_prefill", "moe_impl")) and \
                getattr(ops, "_nki_L", None) is None and not args.cpu:
            # the kernel-layout copy is built layer by layer while the torch copy is freed; compiled graphs of the
            # earlier configs still reference the torch experts (j224: nrt_tensor_allocate status=4): drop them
            import gc
            torch._dynamo.reset()
            ops._compile()
            ops.__dict__.pop("_inflight", None)
            gc.collect()
            log("graphs dropped before the NKI expert layout", json.dumps({"hbm_max_gib": hbm()}))
        for k, v in conf.items():
            if k == "host_threads":  # bench key: torch intra-op threads of the rank's host work
                torch.set_num_threads(int(v))
                ops.__dict__["_step_threads_set"] = True  # (begin's ERGO_STEP_THREADS must not override it)
            elif k == "decode_rows":  # bench key: neuron_ops.DECODE_ROWS (decode row buckets per group), e.g. with 2
                from . import neuron_ops as _NO
                _NO.DECODE_ROWS = tuple(int(x) for x in v)
            elif k == "moe_ctile":  # bench key: moe_kl.DECODE_CTILE (EP decode kernel TensorE column tiling; per call)
                from . import moe_kl as _mk
                _mk.DECODE_CTILE = int(v)
            elif k == "moe_gath1":  # bench key: moe_kl.DECODE_GATH1 (one [rows | mask] all-gather per decode MoE layer)
                from . import moe_kl as _mk
                _mk.DECODE_GATH1 = bool(v)
            elif k == "attn_rows":  # bench key: neuron_ops.DECODE_ATTN_ROWS (decode attention launch buckets; None =
                #                   DECODE_ROWS)
                from . import neuron_ops as _NO
                _NO.DECODE_ATTN_ROWS = tuple(int(x) for x in v) if v else None
            elif k == "split":  # bench key: the gated split's StripeMap for this config (index side only; pools as
                #               allocated): null = the layout's, {"from": tokens, "rep": replicated pages per rank}
                #               (kv_split_from / kv_split_rep_pages: one process prices several gates)
                from .stripes import StripeMap
                sm0 = ops.__dict__.setdefault("_smap0", ops.smap)
                ops.smap = sm0 if not v else StripeMap(sm0.cp, sm0.P, sm0.sp, int(v["from"]) // 128, int(v["rep"]))
            elif k == "cp_spl_merge":  # bench key: cp_attn.SPL_MERGE (attn: split steps in ONE decode part, read at
                #                      index-build time)
                from . import cp_attn as _ca
                _ca.SPL_MERGE = bool(v)
            elif k == "cp_qkv1":  # bench key: cp_attn.QKV1 (CP decode: one [q | k | v] all-gather vs three)
                from . import cp_attn as _ca
                _ca.QKV1 = bool(v)
            elif k == "moe_scratch_out":  # bench key: moe_device.SCRATCH_OUT (EP decode kernel returns its HBM scratch,
                #                         d09c3f4) per config, read at call time
                from merlin.serving.ergo.neuron.ops import moe_device as _md
                _md.SCRATCH_OUT = bool(v)
            elif k == "moe_fused":  # bench key: moe_kl.DECODE_FUSED_ROUTER (fused NKI router + tables vs torch)
                from . import moe_kl as _mk
                _mk.DECODE_FUSED_ROUTER = bool(v)
            elif k == "gc_freeze":  # bench key: move every live object out of the cyclic GC's generations
                import gc
                gc.collect()
                gc.freeze()
            elif k == "pipeline":  # bench key: also measure the pipelined loop (see the timing loop)
                pass
            elif k == "dspark":  # bench key (dspark): verify steps of S tokens + the drafter (see dspark_rows);
                #   optional: "ring" (drafter ring slots incl. scratch: re-attaches at another size), "split" (ctx /
                #   layers / head as 3 regions: per-part synced profile), "ctx_only" (the context write alone)
                d_ = getattr(ops, "dspark", None)
                if d_ is None or int(v.get("n", 3)) != d_.n or (v.get("ring") and int(v["ring"]) != d_.ring + 1):
                    from merlin.serving.ergo.dspark.drafter import CheckpointSource, attach, synth_draft
                    ops.dspark = None
                    import gc
                    gc.collect()
                    attach(ops, n=int(v.get("n", 3)), src=synth_draft(cfg) if args.cpu else CheckpointSource(v.get("dir")),
                           ring=v.get("ring"))
                    ops.dspark.after_step = timed_host("dspark_after_step", ops.dspark.after_step)
                    log("dspark drafter attached", json.dumps({"ring": ops.dspark.ring + 1, "hbm_max_gib": hbm()}))
                ops.dspark.split = bool(v.get("split", 0))
                ops.dspark.ctx_only = bool(v.get("ctx_only", 0))
            elif k != "only":  # bench key: the case names this config runs (default all)
                ops.set_option(k, v)
        for c in cases:
            if "only" in conf and c["name"] not in conf["only"]:
                continue
            for ctx in c["ctx"]:
                at["v"] = f"{conf} {c['name']} ctx {ctx}"
                log("run", at["v"])
                t = time.perf_counter()
                eng.forward(batch(c, ctx))  # compile / load
                first = time.perf_counter() - t
                eng.forward(batch(c, ctx))
                attempts = []
                for att_ in range(1 + max(0, args.retry)):
                    st, host = [], {}
                    for _ in range(args.iters):
                        b = batch(c, ctx)
                        hacc.clear()
                        ops.__dict__["_bprof"] = {}
                        t = time.perf_counter()
                        eng.forward(b)
                        st.append((time.perf_counter() - t) * 1e3)
                        for k, v in list(hacc.items()) + [("begin." + k, v)
                                                          for k, v in ops.__dict__.pop("_bprof").items()]:
                            host.setdefault(k, []).append(v)
                    lb = statistics.median(host["launch_block"]) if host.get("launch_block") else 0.0
                    attempts.append(dict(step_ms=round(statistics.median(st), 2), launch_block_ms=round(lb, 2)))
                    # host contention guard (lead): rank 0's median block-launch host time above --contam-ms marks the
                    # sample contaminated -> measure again (rank 0 decides; every rank runs the same forwards)
                    again = [bool(args.contam_ms) and lb > args.contam_ms and att_ < args.retry]
                    dist.broadcast_object_list(again, src=0)  # (gloo default group)
                    if not again[0]:
                        break
                    log("contaminated sample (launch_block %.1f ms > %.1f): again" % (lb, args.contam_ms))
                pipe = None
                if conf.get("pipeline"):  # bench key: step pipelining (device-side token feed, ErgoEngine.forward(
                    #   feed=, sync=False)): step N+1 launched before N's tokens are read; mean ms per step
                    from .neuron_ops import FEED

                    def fed_batch():
                        nb = batch(c, ctx)
                        for s_ in nb.seqs:
                            s_.tokens = [FEED]
                        return nb
                    pend = eng.forward(batch(c, ctx), sync=False)
                    nxt = eng.forward(fed_batch(), feed=pend, sync=False)  # (compiles the fed first block)
                    pend.result()
                    pend = nxt
                    pend.result()
                    pend = eng.forward(batch(c, ctx), sync=False)
                    t = time.perf_counter()
                    for _ in range(args.iters):
                        nxt = eng.forward(fed_batch(), feed=pend, sync=False)
                        pend.result()
                        pend = nxt
                    last = pend.result()
                    pipe = dict(step_ms=round((time.perf_counter() - t) * 1e3 / args.iters, 2),
                                tokens={str(k): v for k, v in sorted(last.items())[:4]})
                    log("pipelined", json.dumps(pipe))
                per = {}
                for _ in range(args.profile_iters):
                    ops.profile, ops.times = True, {}
                    eng.forward(batch(c, ctx))
                    ops.profile = False
                    for n, v in ops.times.items():
                        per.setdefault(n, []).append((len(v), sum(v), statistics.median(v)))
                regions = {n: dict(calls=v[0][0], total_ms=round(statistics.median(x[1] for x in v), 2),
                                   median_ms=round(statistics.median(x[2] for x in v), 3)) for n, v in per.items()}
                kinds = {}
                for n, r in regions.items():
                    kinds[kind_of(n)] = round(kinds.get(kind_of(n), 0) + r["total_ms"], 2)
                ssum = round(sum(r["total_ms"] for r in regions.values()), 1)
                host_ms = {k: round(statistics.median(v), 2) for k, v in host.items()}
                eq = check(c, ctx, conf)
                row = dict(config=conf, case=c["name"], B=c["B"], ng=c.get("ng", 0), ctx=ctx, check=eq,
                           first_s=round(first, 1), step_ms=round(statistics.median(st), 2),
                           step_p90_ms=round(sorted(st)[int(0.9 * (len(st) - 1))], 2), synced_sum_ms=ssum,
                           gap_ms=round(statistics.median(st) - ssum, 1), kinds_ms=kinds, regions=regions,
                           host_ms=host_ms, attempts=attempts, pipeline=pipe,
                           contaminated=bool(args.contam_ms) and attempts[-1]["launch_block_ms"] > args.contam_ms,
                           hbm_max_gib=hbm())
                res["runs"].append(row)
                log(json.dumps({k: row[k] for k in ("case", "ctx", "first_s", "step_ms", "synced_sum_ms", "kinds_ms",
                                                    "host_ms", "hbm_max_gib")}), json.dumps(eq, default=str)[:300])
                dump()
                if conf.get("dspark"):
                    dspark_rows(c, ctx, conf)

    at["v"] = "coll"
    if args.coll:
        res["coll"] = coll_bench(ops, lay, cfg, args, torch, log)
    dump()
    log("done")
    dist.barrier() if args.cpu else None


def coll_bench(ops, lay, cfg, args, torch, log) -> list:
    """Collective micro-regions at the decode shapes (R = the step's row bucket per DP group, 16 for B <= 16)."""
    c = ops.coll
    H, D, tq = cfg.hidden_size, cfg.head_dim, ops.tq
    dev = ops.dev
    R, dp = args.coll_rows, lay.attn_dp
    items = {
        "empty": (lambda t: t + 1.0, (R, H), torch.bfloat16),
        "moe_gath": (lambda t: c.gath(t), (R, H), torch.bfloat16),
        "moe_red": (lambda t: c.red(t), (dp * R, 2 * H), torch.float32),
        "attn_ar_tp": (lambda t: c.ar(t, "attn_tp"), (R, H), torch.float32),
        "cp_ag_q": (lambda t: c.ag(t, "global_cp"), (R, tq * D), torch.bfloat16),
        "cp_a2a": (lambda t: c.a2a(t, "global_cp"), (dp * R, tq * (D + 2)), torch.float32),
    }
    if args.cpu:
        comp = lambda f: f  # noqa: E731
    else:
        from libtorch_neuronx_lite.compile.native_backend import register
        be = register()
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    out = []
    for name, (fn, shape, dt) in items.items():
        for K in (1, 8):
            def body(t, fn=fn, K=K):
                acc = None
                for k in range(K):  # chained: each call's input depends on the previous output
                    y = fn(t if acc is None else t + acc.reshape(-1)[:1].to(t.dtype))
                    acc = y.float().sum().reshape(1) if acc is None else acc + y.float().sum().reshape(1)
                return acc
            f = comp(body)
            x = torch.ones(shape, dtype=dt).to(dev)
            f(x).cpu()
            ts = []
            for _ in range(args.coll_iters):
                t = time.perf_counter()
                f(x).cpu()
                ts.append((time.perf_counter() - t) * 1e3)
            out.append(dict(name=name, K=K, shape=list(shape), dtype=str(dt), median_ms=round(statistics.median(ts), 4)))
            log("coll", out[-1])
    by = {}
    for r in out:
        by.setdefault(r["name"], {})[r["K"]] = r["median_ms"]
    for r in out:
        if r["K"] == 8:
            r["per_call_ms"] = round((by[r["name"]][8] - by[r["name"]][1]) / 7, 4)
    return out


def gated_pages(sm, npg: int, rid: int) -> list:
    """Page ids of a sequence's npg logical pages under a gated split (StripeMap j0 > 0): page j takes the next slot
    of its key (replicated key j % cp before j0, split key cp + j % ns after), rows offset so that they mostly hold
    different pages (cycling over each key's slots; contents are garbage, as make_batch's)."""
    cur, out = {}, []
    for j in range(npg):
        k = sm.key(j)
        n = cur.get(k, 0)
        cur[k] = n + 1
        out.append(sm.page_id(k, (n + rid * 61) % sm.size(k)))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--layout", default="v1cp-c32")
    ap.add_argument("--weights", default="")
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--global-pages", type=int, default=2050)
    ap.add_argument("--local-pages", type=int, default=128)
    ap.add_argument("--cases", default=DEF_CASES, help="JSON: name, B (rows per group), ng (groups with rows), ctx list")
    ap.add_argument("--configs", default=DEF_CONFIGS, help="JSON list of engine options per config (+ bench key "
                    "'only': case names); 'moe_decode' / 'moe_impl' 'nki' free the torch experts: last. Every (case, "
                    "ctx) is checked (tokens, rank 0's hidden on zeroed pools) against the first config that ran it")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--contam-ms", type=float, default=0.0, help="host contention guard: a sample whose median "
                    "launch_block host ms exceeds this is measured again (0 = off)")
    ap.add_argument("--retry", type=int, default=2, help="re-measurements per contaminated sample")
    ap.add_argument("--headroom-max-gib", type=float, default=8.0)
    ap.add_argument("--profile-iters", type=int, default=3)
    ap.add_argument("--coll", action="store_true", help="collective micro-regions after the configs")
    ap.add_argument("--coll-rows", type=int, default=16)
    ap.add_argument("--coll-iters", type=int, default=30)
    ap.add_argument("--cpu", action="store_true", help="smoke test: tiny synthetic model, CPU ranks (gloo)")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/decode_bench"))
    args = ap.parse_args(argv)
    if args.cpu:
        cores = list(range(args.world))
    else:
        vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
        allc = sorted(int(c) for c in vis.split(",") if c.strip())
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
