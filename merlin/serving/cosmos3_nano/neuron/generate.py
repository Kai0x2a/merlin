"""End-to-end Generator on one trn2.3xlarge chip: diffusers host pipeline + TP=4 device backbone.

    PATH=~/venvs/merlin/bin:$PATH NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 \
    python -m merlin.serving.cosmos3_nano.neuron.generate --model ~/cosmos3/weights/Cosmos3-Nano \
        --height 256 --width 256 --frames 1 [--compare e2e_fixture.pt] [--out out.png|out.mp4] [--json r.json]

Prints the per-transformer-call latency (first call: und prefill + gen; then gen with cached und K/V), the
denoising wall time and, with ``--compare``, the final latent's rel-L2 vs a CPU run of the same request.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from .launch import logger, spawn


def _main(rank, world, args):
    import torch

    from .driver import DeviceBackbone, Driver, follow
    from .engine import TPEngine

    log = logger(rank)
    eng = TPEngine(args.model, rank, world, log=log)
    if rank != 0:
        follow(eng)
        return
    from ..engine.pipeline import build_pipeline
    from ..model.reference import Cosmos3Omni
    from ..model.weights import Source, load_heads

    drv = Driver(eng, world)
    try:
        heads = load_heads(Source(args.model), eng.cfg, with_lm_head=False)
        omni = Cosmos3Omni(eng.cfg, heads, DeviceBackbone(drv), cache_und=not args.no_und_cache)
        pipe, shim = build_pipeline(args.model, omni)
        kw = dict(prompt=args.prompt, height=args.height, width=args.width, num_frames=args.frames,
                  num_inference_steps=args.steps, enable_sound=args.sound, enable_safety_check=False)
        if args.compare:
            fx = torch.load(args.compare, weights_only=False)
            kw = dict(fx["kw"])
        report = {"request": {k: v for k, v in kw.items()}}
        for rep in range(args.reps):
            shim.calls.clear()
            t = time.perf_counter()
            out = pipe(generator=torch.Generator().manual_seed(args.seed), **dict(kw, output_type="latent"))
            t_denoise = time.perf_counter() - t
            calls = list(shim.calls)
            r = dict(rep=rep, denoise_s=t_denoise, calls=len(calls), first_call_ms=1e3 * calls[0],
                     call_ms_p50=1e3 * statistics.median(calls[2:] or calls),
                     transformer_s=sum(calls), host_s=t_denoise - sum(calls))
            if args.compare:
                lat = out.video
                for name in [n for n in ("diffusers_latent", "ref_latent", "fp32_latent") if n in fx]:
                    ref = fx[name].float()
                    r[f"rel_vs_{name}"] = float((lat.float() - ref).norm() / ref.norm())
            log("E2E " + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}))
            report.setdefault("runs", []).append(r)
        if args.out:
            t = time.perf_counter()
            res = pipe(generator=torch.Generator().manual_seed(args.seed), **dict(kw, output_type="pil"))
            from diffusers.utils import export_to_video

            frames = res.video
            if args.out.endswith(".png"):
                frames[0].save(args.out)
            else:
                export_to_video(frames, args.out, fps=24)
            log(f"wrote {args.out} (full request incl. CPU VAE decode {time.perf_counter() - t:.1f}s)")
        report["omni_stats"] = dict(omni.stats)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(report, f, indent=1, default=str)
    finally:
        drv.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="A robot arm picks up a red cube from a wooden table, studio lighting.")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--sound", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--compare")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--no-und-cache", action="store_true",
                    help="baseline: recompute the und tower in every transformer call, as diffusers does")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--port", type=int, default=29601)
    a = ap.parse_args()
    sys.exit(spawn(_main, list(range(a.tp)), a.port, a))


if __name__ == "__main__":
    main()
