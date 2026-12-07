"""On-device (trn2.3xlarge, TP=4) parity + latency for the Reasoner and Generator backbone paths.

    PATH=~/venvs/merlin/bin:$PATH NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 \
    python -m merlin.serving.cosmos3_nano.neuron.device_parity --model ~/cosmos3/weights/Cosmos3-Nano \
        --gen-fixture t2i256.pt --gen-gold t2i256_fp32ref.pt --ar-fixture ar.pt [--tp 4] [--json out.json]

Reasoner: teacher-forced logits vs the CPU BF16 / FP32 reference (cosine, rel-L2, argmax agreement), then a
free-running greedy decode compared token by token. Generator: the captured diffusers transformer calls
(cond / uncond of denoising step 0) through ``Cosmos3Omni`` with the device backbone, vs the diffusers BF16
output and the FP32 reference; then the same calls again with the prompt's und K/V cached (a denoising step).
Exits non-zero when a check fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from .launch import logger, spawn

# Pass bands (BF16 TP4 device vs references). The CPU BF16 reference itself is ~1.0e-2 rel from diffusers BF16
# and ~1.2e-2 from FP32 on the T2I fixture, so the device must stay within the same BF16 noise band.
GEN_REL_MAX = 3e-2
AR_COS_MIN = 0.995


def _rel(a, b):
    import torch

    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / b.norm().clamp_min(1e-12)), float(torch.nn.functional.cosine_similarity(a, b, 0))


def _main(rank, world, args):
    import torch

    from .driver import DeviceBackbone, Driver, follow, greedy
    from .engine import TPEngine

    log = logger(rank)
    eng = TPEngine(args.model, rank, world, layers=args.layers, log=log)
    if rank != 0:
        follow(eng)
        return
    from ..model.reference import Cosmos3Omni
    from ..model.weights import Source, load_heads

    drv = Driver(eng, world)
    report, ok = {"tp": world}, True
    try:  # any rank-0 failure must still release ranks 1.. from follow()
        heads = load_heads(Source(args.model), eng.cfg, with_lm_head=False)
        model = Cosmos3Omni(eng.cfg, heads, DeviceBackbone(drv), cache_und=not args.no_und_cache)
        if args.ar_fixture:
            fx = torch.load(args.ar_fixture, weights_only=False)
            report["ar"] = []
            for i, ids in enumerate(fx["prompts"]):
                ref16, ref32 = fx["bf16"][i], fx["fp32"][i]
                n = min(args.ar_new, len(ref32["tokens"]))
                t = time.perf_counter()
                _, lg = greedy(drv, model, ids, n, force=ref32["tokens"][:n])
                t_tf = time.perf_counter() - t
                cos32 = [_rel(lg[j], ref32["logits"][j])[1] for j in range(n)]
                cos16 = [_rel(lg[j], ref16["logits"][j])[1] for j in range(n)]
                agree = sum(int(lg[j].argmax()) == ref32["tokens"][j] for j in range(n)) / n
                # free-running greedy, timed (prefill, then each decode step); run twice, keep the second
                for _ in range(2):
                    times = []
                    toks, _ = greedy(drv, model, ids, n, times=times)
                match16 = next((j for j in range(n) if toks[j] != ref16["tokens"][j]), n)
                match32 = next((j for j in range(n) if toks[j] != ref32["tokens"][j]), n)
                r = dict(prompt_len=len(ids), steps=n, logit_cos_vs_fp32_min=min(cos32),
                         logit_cos_vs_bf16_min=min(cos16), argmax_agree_vs_fp32=agree,
                         greedy_prefix_match_bf16=match16, greedy_prefix_match_fp32=match32,
                         prefill_ms=1e3 * times[0], decode_ms_p50=1e3 * statistics.median(times[1:]),
                         decode_ms_p90=1e3 * sorted(times[1:])[int(0.9 * (len(times) - 2))], teacher_forced_s=t_tf)
                log(f"AR prompt {i}: " + json.dumps({k: round(v, 5) if isinstance(v, float) else v
                                                    for k, v in r.items()}))
                report["ar"].append(r)
                ok &= min(cos32) >= AR_COS_MIN
        report["gen"] = []
        golds = (args.gen_gold or "").split(",") if args.gen_gold else []
        for fi, fpath in enumerate((args.gen_fixture or "").split(",") if args.gen_fixture else []):
            fx = torch.load(fpath, weights_only=False)
            gold = torch.load(golds[fi], weights_only=False) if fi < len(golds) and golds[fi] else None
            for rep in range(args.gen_reps):
                for i, (kw, want) in enumerate(fx["calls"]):
                    t = time.perf_counter()
                    got = model(**kw)
                    dt = 1e3 * (time.perf_counter() - t)
                    rd, cd = _rel(got[0][0], want[0][0])
                    rg = _rel(got[0][0], gold[i][0])[0] if gold else None
                    rs = _rel(got[1][0], want[1][0])[0] if want[1] is not None else None
                    ra = _rel(got[2][0], want[2][0])[0] if want[2] is not None else None
                    r = dict(fixture=fpath.split("/")[-1], rep=rep, call=i, S=kw["sequence_length"], und=kw["und_len"],
                             ms=dt, rel_vs_diffusers=rd, cos_vs_diffusers=cd, rel_vs_fp32=rg,
                             sound_rel_vs_diffusers=rs, action_rel_vs_diffusers=ra, und_cached=rep > 0)
                    log("GEN " + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}))
                    report["gen"].append(r)
                    ok &= rd < GEN_REL_MAX and all(x is None or x < GEN_REL_MAX for x in (rs, ra))
            steps = [r["ms"] for r in report["gen"] if r["und_cached"] and r["fixture"] == fpath.split("/")[-1]]
            if steps:
                report.setdefault("gen_cached_call_ms_median", {})[fpath.split("/")[-1]] = statistics.median(steps)
        report["model_stats"] = dict(model.stats)
        report["ok"] = bool(ok)
        log("REPORT " + json.dumps(report))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(report, f, indent=1)
    finally:
        drv.stop()
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--layers", type=int, default=None, help="debug: first N layers only")
    ap.add_argument("--ar-fixture")
    ap.add_argument("--ar-new", type=int, default=32)
    ap.add_argument("--gen-fixture")
    ap.add_argument("--gen-gold")
    ap.add_argument("--gen-reps", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--no-und-cache", action="store_true",
                    help="baseline: recompute the und tower in every transformer call, as diffusers does")
    ap.add_argument("--port", type=int, default=29591)
    a = ap.parse_args()
    sys.exit(spawn(_main, list(range(a.tp)), a.port, a))


if __name__ == "__main__":
    main()
