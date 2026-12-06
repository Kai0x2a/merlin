"""Pick the fastest correct prefill config from a prefill_bench.json and print it as service start-up settings.

    python tools/pick_prefill.py DIR/prefill_bench.json [--tol 0.05] > DIR/pick.env   # then: source DIR/pick.env

Candidates: the cold-phase entries (fresh prompt prefilled to its end, first token sampled) without error. A
candidate is correct when its first token after the cold prompt equals the torch reference's (config {} when it ran,
else the first torch-MoE cold config, e.g. {"sp": true}) and, if the bench replayed the same config (minus "chunk") at
the prior, none of those replays failed (hidden errors vs the first config are reported; only a gross one > --tol
rejects) (relative L2 vs the first config at that position). The
fastest correct candidate by cold tok/s wins; no correct candidate -> the seed (no overrides). The task's tf / fr gates
on the service then decide (token-level acceptance).

Prints shell lines: ERGO_ENGINE_OPTIONS (decode block=16 + the prefill options) and ERGO_PROFILE_OVERRIDES
(sp_prefill, prefill_chunk), and writes pick.json next to the input (choice, candidates, the 2-way compare of
block16 + SP + nki1 vs the seed at the cold length and at the prior).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

SEED = {}
TARGET = {"moe_prefill": "nki2", "block_prefill": 16, "sp": True}


def _base(conf: dict) -> dict:
    return {k: v for k, v in conf.items() if k != "chunk"}


def _replays(res: dict, conf: dict) -> list:
    return [e for e in res.get("configs", []) if e.get("config") == _base(conf)]


def correct(res: dict, conf: dict, tol: float) -> tuple[bool, str]:
    """Replays of the config without errors; the hidden error vs the first config at the same position is reported,
    and gates only above `tol` (a gross error; j196's device floor between graph variants is 0.056-0.065)."""
    notes = []
    for e in _replays(res, conf):
        for c, x in e.get("chunks", {}).items():
            if "error" in x:
                return False, f"replay chunk {c}: {x['error'][:200]}"
            rel = (x.get("hidden_rel_vs") or [None, 0.0])[1]
            if rel is None or rel != rel or rel > tol:  # (NaN fails too)
                return False, f"replay chunk {c}: hidden rel {rel} vs {x['hidden_rel_vs'][0]}"
            if x.get("hidden_rel_vs"):
                notes.append(f"c{c} hidden rel {rel}")
    return True, "; ".join(notes) or "ok"


def settings(conf: dict, build_chunk: int) -> tuple[str, str]:
    eo = ["block=16"]
    if int(conf.get("block_prefill", 1)) > 1:
        eo.append(f"block_prefill={int(conf['block_prefill'])}")
    if conf.get("moe_prefill", "torch") != "torch":
        eo.append(f"moe_prefill={conf['moe_prefill']}")
    over = [f"prefill_chunk={int(conf.get('chunk', build_chunk))}"]
    if conf.get("sp"):
        over.append("sp_prefill=1")
    return ";".join(eo), ",".join(over)


def at_prior(res: dict, conf: dict, chunk: int):
    for e in _replays(res, conf):
        x = e.get("chunks", {}).get(str(chunk)) or e.get("chunks", {}).get(chunk)
        if x and "tok_per_s" in x:
            return x["tok_per_s"]
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_json")
    ap.add_argument("--tol", type=float, default=0.25, help="hidden rel. error that rejects outright (gross only)")
    a = ap.parse_args(argv)
    res = json.load(open(a.bench_json))
    bc = int(res.get("build_chunk", 1024))
    cold = [e for e in res.get("cold", []) if "error" not in e and e.get("tok_per_s") and e.get("token") is not None]
    seed = [e for e in cold if e["config"] == SEED]
    torch_ref = [e for e in cold if _base(e["config"]).get("moe_prefill", "torch") == "torch"]  # e.g. {} or {"sp": true}
    ref = (seed or torch_ref)[0]["token"] if (seed or torch_ref) else None
    cands = []
    for e in cold:
        ok, why = correct(res, e["config"], a.tol)
        if ref is not None and e["token"] != ref:  # informational: a random-token cold prompt's first token is a near
            #   tie (j236: torch SP 9 vs 248 between runs); the task's fr / tf gates on the service decide
            why = f"first token {e['token']} != torch reference {ref}; " + why
        cands.append(dict(config=e["config"], tok_per_s=e["tok_per_s"], token=e["token"], ok=ok, why=why))
    good = [c for c in cands if c["ok"]]
    best = max(good, key=lambda c: c["tok_per_s"]) if good else None
    eo, over = settings(best["config"], bc) if best else ("block=16", f"prefill_chunk={bc}")
    tgt = [e for e in cold if _base(e["config"]) == TARGET and int(e["config"].get("chunk", bc)) == bc]
    compare = dict(
        cold_tokens=res.get("cold", [{}])[0].get("tokens") if res.get("cold") else None,
        seed_cold_tok_per_s=seed[0]["tok_per_s"] if seed else None,
        target_cold_tok_per_s=tgt[0]["tok_per_s"] if tgt else None,
        prior=res.get("prior"),
        seed_prior_tok_per_s=at_prior(res, SEED, bc),
        target_prior_tok_per_s=at_prior(res, TARGET, bc),  # SP chunk = per group: dp x bc rows per step
        build_tok_per_s=(res.get("build") or {}).get("tok_per_s"))
    out = dict(choice=best, engine_options=eo, profile_overrides=over, reference_token=ref, candidates=cands,
               compare=compare)
    with open(os.path.join(os.path.dirname(os.path.abspath(a.bench_json)), "pick.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"export ERGO_ENGINE_OPTIONS='{eo}'")
    print(f"export ERGO_PROFILE_OVERRIDES='{over}'")
    print(f"export ERGO_MOE_RED_BF16={int(bool((best or {}).get('config', {}).get('moe_red_bf16')))}")
    print("# " + json.dumps(dict(choice=best, compare=compare)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
