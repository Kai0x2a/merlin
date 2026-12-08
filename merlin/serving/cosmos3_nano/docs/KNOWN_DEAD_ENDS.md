# Known Dead Ends & Trainium2 Lessons (`merlin/serving/cosmos3_nano`)

Found during the Cosmos3-Nano bring-up on `trn2.3xlarge` (TP=4 over 4 LNC=2 logical cores, `neuronx-cc 2.28`,
`libtorch-neuronx-lite`).

1. **Unthrottled per-layer launches overflow the NRT execution queue.** 36 layers x several graphs per call are
   queued faster than they run; NRT holds ~63 executions per core and fails with "Execution Queue Full".
   Waiting on the output from 12 launches back still overflowed; 4 back works with no measurable cost
   (`LAG` in `neuron/engine.py`).

2. **Power-of-two gen buckets above 2048 waste attention + GEMM work.** 480p x 93 frames is 9360 gen tokens;
   a 10240 bucket ran 3.03 s/call vs 2.66 s/call at 9472 (multiple of 256, `GEN_ALIGN`). Gen buckets above
   2048 are 256-aligned.

3. **One graph for all 36 decode layers is not faster than 12 per graph.** One launch per layer: 15.8 ms/token;
   12 layers per graph: 11.5 ms; all 36 in one graph: 11.7 ms (and a much longer compile). Decode is now at
   96% of the measured weight-streaming + all-reduce bound; further gains need FP8 weights or NKI streaming.

4. **The und K/V reuse saves more than the und tower costs at 93 frames (open).** Without reuse a 93-frame
   call is 3.04 s, with reuse 2.68 s: ~360 ms saved, while the und tower alone at that prompt length is ~25 ms.
   Not yet explained; do not use the difference as an estimate of und cost.

5. **Host-side pitfalls in the diffusers pipeline:**
   - The pipeline requires `transformer` to be a `diffusers.ModelMixin`; the shim subclasses it.
   - Loading with the default safety checker imports `cosmos_guardrail` (not installed); pass
     `enable_safety_checker=False` for benchmarking and run NVIDIA's guardrail in a served deployment.
   - Parity fixtures captured with `output_type="latent"`: re-run with `output_type="pil"` to save images.

6. **Environment:** `neuronx-cc` is spawned by name, so the venv's `bin/` must be on `PATH` (otherwise
   `posix_spawn` fails). `import torch._dynamo` inside a function makes `torch` a local name there
   (`UnboundLocalError`); import it at module top.
