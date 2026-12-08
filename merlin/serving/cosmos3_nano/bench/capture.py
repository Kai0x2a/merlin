"""Capture real ``Cosmos3OmniTransformer`` calls from the diffusers pipeline (CPU) as parity fixtures.

    python -m merlin.serving.cosmos3_nano.bench.capture --model ~/cosmos3/weights/Cosmos3-Nano \
        --out /path/fixture_t2i256.pt --height 256 --width 256 --frames 1 --calls 2

Saves {"calls": [(kwargs, outputs), ...], "meta": {...}}: the first ``--calls`` transformer calls (step 0 cond,
step 0 uncond, ...) with their diffusers outputs, then stops the pipeline.
"""

from __future__ import annotations

import argparse
import time

import torch


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A robot arm picks up a red cube from a wooden table, studio lighting.")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--sound", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    from diffusers import Cosmos3OmniPipeline

    t0 = time.time()
    # latent-only fixtures: the cosmos_guardrail checker only screens decoded video
    pipe = Cosmos3OmniPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, enable_safety_checker=False)
    pipe.safety_checker = None
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    tr = pipe.transformer
    calls = []
    orig = tr.forward

    def fwd(*args, **kw):
        assert not args
        t = time.time()
        out = orig(**kw)
        print(f"call {len(calls)}: S={kw['sequence_length']} und={kw['und_len']} {time.time() - t:.1f}s", flush=True)
        clone = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kw.items()}
        calls.append((clone, out))
        if len(calls) >= a.calls:
            raise _Stop
        return out

    tr.forward = fwd
    try:
        pipe(prompt=a.prompt, height=a.height, width=a.width, num_frames=a.frames, num_inference_steps=a.steps,
             enable_sound=a.sound, generator=torch.Generator().manual_seed(0), output_type="latent",
             enable_safety_check=False)
    except _Stop:
        pass
    torch.save({"calls": calls, "meta": vars(a)}, a.out)
    print(f"saved {len(calls)} calls -> {a.out}")


if __name__ == "__main__":
    main()
