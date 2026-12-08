"""Compare a backbone on captured diffusers transformer calls (``bench/capture.py`` fixtures).

    python -m merlin.serving.cosmos3_nano.bench.parity --model ~/cosmos3/weights/Cosmos3-Nano \
        --fixture fixture.pt [--backend ref|neuron]

Prints, per call and modality, the relative L2 error and cosine vs the diffusers output.
"""

from __future__ import annotations

import argparse
import time

import torch


def rel(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / b.norm().clamp_min(1e-12)), float(torch.nn.functional.cosine_similarity(a, b, 0))


def compare(model, calls, log=print) -> list[dict]:
    rows = []
    for i, (kw, want) in enumerate(calls):
        t = time.time()
        got = model(**kw)
        dt = time.time() - t
        for name, w, g in zip(("vision", "sound", "action"), want, got):
            if w is None:
                continue
            r, c = rel(g[0], w[0])
            rows.append(dict(call=i, modality=name, rel=r, cos=c, s=dt))
            log(f"call {i} {name:6s} rel={r:.4e} cos={c:.6f} ({dt:.1f}s)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--cache-und", action="store_true")
    a = ap.parse_args()
    from ..model.reference import Cosmos3Omni

    fx = torch.load(a.fixture, weights_only=False)
    t = time.time()
    m = Cosmos3Omni.from_pretrained(a.model, cache_und=a.cache_und)
    print(f"loaded reference in {time.time() - t:.0f}s")
    compare(m, fx["calls"])


if __name__ == "__main__":
    main()
