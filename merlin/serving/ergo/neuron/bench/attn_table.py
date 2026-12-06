"""Turn bench_attn JSONL rows into the attention time table (markdown + a compact JSON for the simulator).

    python -m merlin.serving.ergo.neuron.bench.attn_table ROWS.jsonl [--md OUT.md] [--json OUT.json]

Derived columns: decode `attn_ms` = decode - decode_noattn at the same (B, tq) (the attention + KV-read share of the
fused block), `kv_GBps` = KV bytes read by the attention / attn time (global: B * ctx * 512 B per rank-layer; local:
B * 1024 slots * 512 B), prefill `TFps` = 4 * tq * D * T * (prior + T/2) / time (causal chunk; local: window).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

D = 128


def load(path):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if r.get("ok") and "device_ms" in r and not r.get("check")]


def derive(rows):
    noattn = {(r["B"], r["tq"]): r["device_ms"] for r in rows if r["op"] == "decode_noattn"}
    out = []
    for r in rows:
        r = dict(r)
        if r["op"] == "decode":
            base = noattn.get((r["B"], r["tq"]))
            if base is not None:
                r["noattn_ms"] = base
                r["attn_ms"] = max(r["device_ms"] - base, 0.0)
            slots = r["ctx"] if r["kind"] == "global" else 1024
            kv_bytes = r["B"] * slots * 2 * D * 2
            r["kv_MB"] = kv_bytes / 1e6
            if r.get("attn_ms"):
                r["kv_GBps"] = kv_bytes / (r["attn_ms"] * 1e-3) / 1e9
        elif r["op"] == "prefill_attn":
            T, prior = r["T"], r["ctx"]
            keys = (min(prior, 512) + 256) if r["kind"] == "local" else (prior + T / 2)
            r["TFps"] = 4 * r["tq"] * D * T * keys / (r["device_ms"] * 1e-3) / 1e12
        out.append(r)
    return out


def markdown(rows):
    L = []
    by = defaultdict(list)
    for r in rows:
        by[r["op"]].append(r)

    def f(x, n=3):
        return "" if x is None else f"{x:.{n}f}"

    if by["decode"]:
        L.append("### Decode block (one layer, per rank; QKV + QK-norm + RoPE + attention + KV append + o-proj)\n")
        L.append("| kind | tq | B | ctx/rank | device ms | no-attn ms | attn ms | KV MB | KV GB/s |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in sorted(by["decode"], key=lambda r: (r["kind"], -r["tq"], r["ctx"], r["B"])):
            ctx = r["ctx"] if r["kind"] == "global" else "win 512 (1024 slots)"
            L.append(f"| {r['kind']} | {r['tq']} | {r['B']} | {ctx} | {f(r['device_ms'])} | {f(r.get('noattn_ms'))} | "
                     f"{f(r.get('attn_ms'))} | {f(r['kv_MB'], 1)} | {f(r.get('kv_GBps'), 0)} |")
        L.append("")
    if by["prefill_attn"]:
        L.append("### Prefill attention (one layer, one sequence chunk, per rank; nkilib attention_segmented_cte)\n")
        L.append("| kind | tq | T | prior | device ms | TF/s |")
        L.append("|---|---|---|---|---|---|")
        for r in sorted(by["prefill_attn"], key=lambda r: (r["kind"], -r["tq"], r["T"], r["ctx"])):
            L.append(f"| {r['kind']} | {r['tq']} | {r['T']} | {r['ctx']} | {f(r['device_ms'])} | {f(r['TFps'], 1)} |")
        L.append("")
    other = by["kv_write"] + by["prefill_qkv"] + by["o_proj"]
    if other:
        L.append("### Prefill pieces (per rank, one layer)\n")
        L.append("| op | tq | T | device ms |")
        L.append("|---|---|---|---|")
        for r in sorted(other, key=lambda r: (r["op"], -(r.get("tq") or 0), r["T"])):
            L.append(f"| {r['op']} | {r.get('tq', '')} | {r['T']} | {f(r['device_ms'])} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = derive(load(a.rows))
    md = markdown(rows)
    if a.md:
        open(a.md, "w").write(md + "\n")
    else:
        print(md)
    if a.json:
        keep = ("op", "kind", "B", "tq", "ctx", "T", "device_ms", "p90_ms", "noattn_ms", "attn_ms", "kv_GBps", "TFps")
        json.dump([{k: r[k] for k in keep if k in r} for r in rows], open(a.json, "w"), indent=0)


if __name__ == "__main__":
    main()
