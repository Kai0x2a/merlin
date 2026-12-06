#!/usr/bin/env python3
"""Measure how exactly Ergo's MXFP4 routed experts re-encode as FP8 E4M3 under each scale granularity.

For every MoE layer and projection (up_proj, down_proj):
  * exponent spread over ALL experts from the E8M0 scales alone (every block counted, zero blocks included: an upper
    bound on the spread the encoder sees, since it ignores all-zero blocks), per granularity b128 / b512 / row / expert;
  * full encode -> decode error vs the exact MXFP4 dequant on `--experts-per-layer` sampled experts (deterministic
    sample), per granularity: relative Frobenius, max abs, fraction of changed / flushed non-zeros.
Writes JSON (all numbers) and prints a markdown summary.

  python tools/analyze_expert_fp8.py --model /scratch/models/ergo/mxfp4 --out evidence/fp8_analysis.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))


def _layer_job(args):
    model, L, n_exp, shift, threads = args
    import torch
    from safetensors import safe_open

    from merlin.serving.ergo.weights import mxfp4 as M

    torch.set_num_threads(threads)
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    res = {"layer": L}
    g = torch.Generator().manual_seed(1000 + L)
    sample = sorted(torch.randperm(256, generator=g)[:n_exp].tolist())
    res["sampled_experts"] = sample
    for proj in ("up_proj", "down_proj"):
        name = f"layers.{L}.feed_forward.{proj}"
        with safe_open(os.path.join(model, idx[name + "_scale"]), "pt") as f:
            s_all = f.get_tensor(name + "_scale")
        r = {"scale_shape": list(s_all.shape)}
        hist = torch.bincount(s_all.flatten().long(), minlength=256)
        r["e8m0_min"] = int(hist.nonzero().min()); r["e8m0_max"] = int(hist.nonzero().max())
        r["e8m0_nan"] = int(hist[255])
        r["spread_all_blocks"] = M.spread_stats(s_all, torch.ones_like(s_all, dtype=torch.bool))
        with safe_open(os.path.join(model, idx[name]), "pt") as f:
            sl = f.get_slice(name)
            errs = {gr: [] for gr in M.GRANULARITIES}
            spreads = []
            zero_blocks = 0; nblocks = 0
            for e in sample:
                b = sl[e:e + 1]
                s = s_all[e:e + 1]
                nz = M.block_nonzero(b)
                zero_blocks += int((~nz).sum()); nblocks += nz.numel()
                spreads.append(M.spread_stats(s, nz))
                ref = M.dequant(b, s)
                for gr in M.GRANULARITIES:
                    errs[gr].append(M.error_stats(ref, M.decode_fp8(M.encode_fp8(b, s, gr, shift=shift))))
        r["zero_block_frac_sampled"] = zero_blocks / max(nblocks, 1)
        r["spread_sampled_nonzero"] = {gr: {"max": max(sp[gr]["max"] for sp in spreads),
                                            "frac_gt12": sum(sp[gr]["frac_gt12"] for sp in spreads) / len(spreads)}
                                       for gr in spreads[0]}
        r["error_sampled"] = {gr: {"rel_fro_max": max(x["rel_fro"] for x in v),
                                   "max_abs": max(x["max_abs"] for x in v),
                                   "max_abs_rel_to_absmax": max(x["max_abs_rel_to_absmax"] for x in v),
                                   "frac_changed": sum(x["frac_changed"] for x in v) / len(v),
                                   "frac_flushed": sum(x["frac_flushed"] for x in v) / len(v)}
                              for gr, v in errs.items()}
        res[proj] = r
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("ERGO_MODEL_DIR", "/scratch/models/ergo/mxfp4"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="1-63", help="e.g. 1-63 or 1,10,63")
    ap.add_argument("--experts-per-layer", type=int, default=4)
    ap.add_argument("--shift", type=int, default=5)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    layers = []
    for part in a.layers.split(","):
        lo, _, hi = part.partition("-")
        layers += list(range(int(lo), int(hi or lo) + 1))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(_layer_job, [(a.model, L, a.experts_per_layer, a.shift, a.threads) for L in layers]))
    out = {"model": a.model, "shift": a.shift, "experts_per_layer": a.experts_per_layer, "seconds": time.time() - t0,
           "layers": results}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)

    grs = ["b128", "b512", "row", "expert"]
    print(f"# MXFP4 -> FP8 analysis ({len(layers)} layers, {a.experts_per_layer} sampled experts/layer, shift {a.shift}, "
          f"{out['seconds']:.0f}s)\n")
    for proj in ("up_proj", "down_proj"):
        rs = [r[proj] for r in results]
        print(f"## {proj}  E8M0 range [{min(r['e8m0_min'] for r in rs)}, {max(r['e8m0_max'] for r in rs)}], "
              f"NaN scales {sum(r['e8m0_nan'] for r in rs)}, zero blocks (sampled) "
              f"{sum(r['zero_block_frac_sampled'] for r in rs) / len(rs):.2e}\n")
        print("| granularity | max spread (all blocks, all experts) | frac blocks d>12 (all) | max spread (sampled, nz) |"
              " rel Fro err (max) | max abs err | max abs / absmax | frac changed | frac flushed |")
        print("|---|---|---|---|---|---|---|---|---|")
        for gr in ["b32"] + grs:
            sp = [r["spread_all_blocks"].get(gr) for r in rs]
            spn = [r["spread_sampled_nonzero"].get(gr) for r in rs]
            er = [r["error_sampled"][gr] for r in rs]
            print(f"| {gr} | {max(x['max'] for x in sp) if sp[0] else 0} | "
                  f"{(sum(x['frac_gt12'] for x in sp) / len(sp)) if sp[0] else 0:.2e} | "
                  f"{max(x['max'] for x in spn) if spn[0] else 0} | {max(x['rel_fro_max'] for x in er):.2e} | "
                  f"{max(x['max_abs'] for x in er):.2e} | {max(x['max_abs_rel_to_absmax'] for x in er):.2e} | "
                  f"{sum(x['frac_changed'] for x in er) / len(er):.2e} | {sum(x['frac_flushed'] for x in er) / len(er):.2e} |")
        print()


if __name__ == "__main__":
    main()
