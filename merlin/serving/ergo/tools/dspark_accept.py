"""DSpark acceptance on Ergo's own greedy outputs, CPU only (no device).

  # 1. target features: CPU reference (fp32, MXFP4 experts), teacher-forced over prompt + greedy output of each
  #    record; saves the outputs of layers [1, 16, 31, 46, 61] for every position, and the head argmax (check)
  python tools/dspark_accept.py feats --records ergo/reference/golden/oracle --out /work-out/feats --threads 16
  # 2. drafter: drafts for every anchor position of the output region, accepted lengths, simulated spec decode
  python tools/dspark_accept.py accept --feats /work-out/feats --out /work-out/accept.json --threads 16

Greedy speculative decoding is exact by construction (every emitted token is the target's argmax on the greedy path),
so the acceptance of a draft at anchor position p only needs the target's greedy tokens after p: the record's
output_ids. Per anchor the drafter runs one block of 8 (causal block: its first N drafts are those of an N-block);
a step at anchor i accepts k = the leading drafts equal to output_ids[i+1 ..] (k <= N) and emits k + 1 tokens.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import torch


def load_records(path: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(path, "*.json"))) if os.path.isdir(path) else [path]
    return [json.load(open(f)) for f in files]


def cmd_gen(a):
    """Greedy Ergo outputs (CPU reference, MXFP4 experts) for the agentic prompts of tools/dspark_prompts.py, saved
    as oracle-format records (prompt_ids, output_ids, ...)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dspark_prompts import CASES, long_cases
    if a.set == "long":
        CASES = long_cases()
    from merlin.serving.ergo.reference.config import DEFAULT_MODEL_DIR
    from merlin.serving.ergo.reference.make_oracle import _prompt, make_model
    from merlin.serving.ergo.reference.tokenizer import ErgoTokenizer
    torch.set_num_threads(a.threads)
    tok = ErgoTokenizer(DEFAULT_MODEL_DIR)
    cases = [c for c in CASES if not a.only or c["name"] in a.only.split(",")]
    prompts = [_prompt(tok, c) for c in cases]
    m = make_model("mxfp4", log=print)
    t0 = time.time()
    res = m.generate([p[1] for p in prompts], max_new=a.max_new, stop_on_eos=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c, (text, ids), r in zip(cases, prompts, res):
        rec = dict(name=c["name"], kind="agentic", prompt_text=text, prompt_ids=ids, output_ids=r["output_ids"],
                   output_text=tok.decode(r["output_ids"]), stopped_on_eos=r["stopped_on_eos"], margins=r["margins"])
        (out / f"{c['name']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"{c['name']}: prompt {len(ids)} output {len(r['output_ids'])}", flush=True)
    print(f"gen done in {time.time() - t0:.0f} s", flush=True)


def cmd_feats(a):
    from merlin.serving.ergo.reference.config import DEFAULT_MODEL_DIR, ErgoConfig
    from merlin.serving.ergo.reference import model as RM
    from merlin.serving.ergo.reference.model import ErgoReference
    from merlin.serving.ergo.dspark.draft_ref import DSparkDraft  # noqa: F401  (import check)
    torch.set_num_threads(a.threads)
    routes = []  # (layer order) router ids [rows, 8] of every MoE layer (expert overlap of consecutive tokens)
    if a.routes:
        _router = RM.ops.router

        def router(h, *k, **kw):
            w, ids, x = _router(h, *k, **kw)
            routes.append(ids.clone())
            return w, ids, x
        RM.ops.router = router
    cfg = ErgoConfig.from_model_dir(DEFAULT_MODEL_DIR)
    layers = [int(x) for x in a.layers.split(",")]
    recs = load_records(a.records)
    if a.only:
        recs = [r for r in recs if r["name"] in a.only.split(",")]
    ref = ErgoReference(DEFAULT_MODEL_DIR, cfg, log=print)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs, spans, ids, r = [], [], [], 0
    for rec in recs:
        t = list(rec["prompt_ids"]) + list(rec["output_ids"][:-1])
        ids.append(torch.tensor(t, dtype=torch.long))
        seqs.append(ref.new_state())
        spans.append((r, r + len(t)))
        r += len(t)
    t0 = time.time()
    with torch.no_grad():
        x = ref.embed(torch.cat(ids))
        caps = {}
        for i in range(cfg.num_hidden_layers):
            tl = time.time()
            x = ref.layer(i, x, seqs, spans)
            if i in layers:
                caps[i] = x.clone()
            print(f"layer {i} {time.time() - tl:.1f} s (total {time.time() - t0:.0f} s)", flush=True)
        for rec, (r0, r1) in zip(recs, spans):
            P = len(rec["prompt_ids"])
            rows = torch.arange(r0 + P - 1, r1)                          # predicts output_ids[0 ..]
            am = ref.head(x[rows]).argmax(-1)
            feats = torch.stack([caps[i][r0:r1] for i in layers], dim=1)  # [T, 5, H]
            agree = int((am == torch.tensor(rec["output_ids"])).sum())
            rt = torch.stack([t[r0:r1] for t in routes], dim=0).to(torch.int16) if routes else None  # [63, T, 8]
            torch.save(dict(name=rec["name"], prompt_len=P, output_ids=rec["output_ids"],
                            prompt_ids=rec["prompt_ids"], feats=feats, layers=layers, argmax=am, routes=rt),
                       out / f"{rec['name']}.pt")
            print(f"{rec['name']}: T {r1 - r0}, head argmax == output_ids at {agree}/{len(rec['output_ids'])}", flush=True)
    print(f"feats done in {time.time() - t0:.0f} s", flush=True)


def accepted(drafts: torch.Tensor, outs: list, i: int) -> list:
    """Per anchor i (anchor = outs[i]): the number of leading drafts equal to outs[i+1 ..], for every N (cumulative
    match up to N, capped by the tokens left)."""
    n = drafts.shape[0]
    res, k = [], 0
    for j in range(n):
        if i + 1 + j < len(outs) and int(drafts[j]) == outs[i + 1 + j] and k == j:
            k += 1
        res.append(k)
    return res  # res[N-1] = accepted drafts with an N-block


def simulate(acc: list, M: int, N: int) -> tuple[int, int]:
    """Spec decode over output_ids[0 .. M-1] starting at anchor 0 (the token prefill sampled): returns (steps,
    tokens emitted after the first)."""
    i, steps = 0, 0
    while i < M - 1:
        k = acc[i][N - 1]
        i += k + 1
        steps += 1
    return steps, M - 1


def cmd_accept(a):
    from merlin.serving.ergo.reference.config import DEFAULT_MODEL_DIR
    from merlin.serving.ergo.reference.weights import Checkpoint
    from merlin.serving.ergo.dspark.draft_ref import DSparkDraft
    torch.set_num_threads(a.threads)
    ck = Checkpoint(DEFAULT_MODEL_DIR)
    emb = ck.f32("tok_embeddings.weight")
    head = ck.f32("output.weight")
    variants = [v for v in a.variants.split(",")]
    files = sorted(glob.glob(os.path.join(a.feats, "*.pt")))
    report = dict(variants={}, records={})
    for var in variants:
        causal = not var.startswith("bidir")
        markov = "nomarkov" not in var
        Nb = 4 if var.endswith("_n4") else 8
        tail = int(re.search(r"_ctx(\d+)", var).group(1)) if "_ctx" in var else None  # draft context = only the last `tail` prompt
        #   positions + the output (a prefix-cache hit whose cached part has no draft KV)
        dm = DSparkDraft(a.draft_dir, emb, head, causal=causal, markov=markov)
        if "_win" in var:  # a smaller attention window than trained (the drafter's ring / HBM / time trade-off)
            dm.window = int(re.search(r"_win(\d+)", var).group(1))
        if "_topk" in var:  # approximate Markov head over each vocab shard's top-k (one all-gather on device)
            dm.topk = int(re.search(r"_topk(\d+)", var).group(1))
        tot = {N: [0, 0] for N in range(1, Nb + 1)}
        pos_hits = [[0, 0] for _ in range(Nb)]
        conf_rows = []
        for f in files:
            d = torch.load(f)
            P, outs = d["prompt_len"], list(d["output_ids"])
            M = len(outs)
            T = d["feats"].shape[0]
            pos = torch.arange(T)
            t0 = time.time()
            with torch.no_grad():
                K, V = dm.context(d["feats"], pos)
                if "_bf16ring" in var or "_ring8" in var:  # the device ring's storage: bf16 K / V (the batched
                    #   drafter's ERGO_DSPARK_RING8: then E4M3 + one fp32 scale per token and KV head, kvquant)
                    K, V = [k.to(torch.bfloat16).float() for k in K], [v.to(torch.bfloat16).float() for v in V]
                if "_ring8" in var:
                    from merlin.serving.ergo.neuron.engine.kvquant import roundtrip
                    K, V = [roundtrip(k) for k in K], [roundtrip(v) for v in V]
                anchors = torch.tensor(outs[:M - 1])
                apos = torch.arange(P, P + M - 1)
                drafts, conf, base1 = [], [], []
                for a0 in range(0, M - 1, a.chunk):
                    cpos = pos.clone()
                    if tail is not None:
                        cpos[:max(0, P - tail)] = 1 << 30  # masked: never < an anchor position
                    hid = dm.block(anchors[a0:a0 + a.chunk], apos[a0:a0 + a.chunk], K, V, cpos, Nb)
                    dr, cf, b1 = dm.sample(hid, anchors[a0:a0 + a.chunk])
                    drafts.append(dr)
                    conf.append(cf)
                    base1.append(b1)
                drafts, conf = torch.cat(drafts), torch.cat(conf)
            acc = [accepted(drafts[i], outs, i) for i in range(M - 1)]
            rec = report["records"].setdefault(d["name"], {})
            rr = {}
            for N in range(1, Nb + 1):
                s, t = simulate(acc, M, N)
                tot[N][0] += s
                tot[N][1] += t
                rr[N] = round(t / max(s, 1), 3)
            for i in range(M - 1):
                k = acc[i][Nb - 1]
                for j in range(Nb):
                    if i + 1 + j >= M:
                        break
                    if j <= k:  # position j was reached (all before it accepted)
                        pos_hits[j][1] += 1
                        pos_hits[j][0] += int(j < k)
                for j in range(Nb):
                    if i + 1 + j < M and j <= k:
                        conf_rows.append((float(conf[i, j]), int(j < k)))
            rec[var] = dict(tau=rr, M=M, P=P, s=round(time.time() - t0, 1),
                            first_drafts=[int(x) for x in drafts[0][:Nb]], first_true=outs[1:1 + Nb])
            print(f"{var} {d['name']}: P {P} M {M} tau(N) {rr} ({time.time() - t0:.0f} s)", flush=True)
        taus = {N: round(t / max(s, 1), 3) for N, (s, t) in tot.items()}
        alpha = [round(h / max(n, 1), 3) for h, n in pos_hits]
        # confidence calibration: mean predicted vs observed acceptance in 5 bins
        bins = []
        cr = sorted(conf_rows)
        for b in range(5):
            part = cr[b * len(cr) // 5:(b + 1) * len(cr) // 5]
            if part:
                bins.append((round(sum(c for c, _ in part) / len(part), 3), round(sum(y for _, y in part) / len(part), 3)))
        report["variants"][var] = dict(tau=taus, alpha_by_position=alpha, conf_bins=bins)
        print(f"== {var}: tau(N) {taus}  alpha by position {alpha}  conf bins (pred, obs) {bins}", flush=True)
        del dm
    Path(a.out).write_text(json.dumps(report, indent=1))


def cmd_routes(a):
    """Expert overlap of consecutive output tokens (feats saved with --routes 1): per window of S tokens and MoE
    layer, the busiest rank's routed-expert items (EP64: rank = expert // 4), averaged; vs uniform routing."""
    files = sorted(glob.glob(os.path.join(a.feats, "*.pt")))
    acc = {S: [0.0, 0] for S in range(1, 10)}
    for f in files:
        d = torch.load(f)
        rt = d.get("routes")
        if rt is None:
            continue
        P, M = d["prompt_len"], len(d["output_ids"])
        r = rt[:, P:].long()  # [layers, M - 1, 8]: the fed output tokens o_0 .. o_{M-2} (decode rows)
        Lr = r.shape[0]
        for S in range(1, 10):
            for i in range(0, r.shape[1] - S + 1, S):
                w = r[:, i:i + S].reshape(Lr, -1)  # [layers, S*8]
                for l in range(Lr):
                    e = torch.unique(w[l])
                    acc[S][0] += float(torch.bincount(e // 4, minlength=64).max())
                    acc[S][1] += 1
    out = {S: round(t / max(n, 1), 3) for S, (t, n) in acc.items()}
    print("busiest-rank items by S (real routing):", out, flush=True)
    Path(a.out).write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--only", default="")
    g.add_argument("--max-new", type=int, default=256)
    g.add_argument("--threads", type=int, default=16)
    g.add_argument("--set", default="agentic", help="agentic | long (tools/dspark_prompts.long_cases)")
    f = sp.add_parser("feats")
    f.add_argument("--routes", type=int, default=0)
    f.add_argument("--records", default="merlin/serving/ergo/reference/golden/oracle")
    f.add_argument("--only", default="")
    f.add_argument("--layers", default="1,16,31,46,61")
    f.add_argument("--out", required=True)
    f.add_argument("--threads", type=int, default=16)
    c = sp.add_parser("accept")
    c.add_argument("--feats", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--draft-dir", default=os.environ.get("ERGO_DSPARK_DIR", "/scratch/models/ergo/dspark"))
    c.add_argument("--variants", default="causal,bidir,causal_nomarkov,bidir_n4")
    c.add_argument("--chunk", type=int, default=32)
    c.add_argument("--threads", type=int, default=16)
    r = sp.add_parser("routes")
    r.add_argument("--feats", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "feats": cmd_feats, "accept": cmd_accept, "routes": cmd_routes}[a.cmd](a)


if __name__ == "__main__":
    main()
