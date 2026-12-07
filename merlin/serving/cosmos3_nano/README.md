# Cosmos3-Nano on one Trainium2 chip (`merlin/serving/cosmos3_nano`)

Bring-up of NVIDIA [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano) (16B omnimodal world model:
Mixture-of-Transformers backbone with an autoregressive *und* tower and a diffusion *gen* tower, 36 layers,
hidden 4096, 32 Q / 8 KV heads, interleaved unified-3D mRoPE) on **one `trn2.3xlarge` chip, TP=4 over the four
LNC=2 logical cores**. Issue #44, milestones 1 and the core of 2: a self-contained CPU reference with
diffusers parity, and the full 36-layer BF16 backbone on the device for both surfaces.

| trn2.3xlarge, TP=4, BF16, real weights | |
|---|---|
| Generator: T2I 256p, 35 UniPC steps x CFG 2 (70 transformer calls), denoise | **2.72 s** (34 ms/call, host 0.26 s) |
| Generator: transformer call, und K/V cached, T2I 480p / T2V+sound 480p 17 frames / T2V 480p 93 frames | **80 ms / 339 ms / 2.68 s** |
| Generator parity vs diffusers BF16 (vision latent velocity, per call) | rel **0.89e-2 - 1.32e-2** (CPU BF16 reference: 1.0e-2) |
| Reasoner: text prefill (29-31 tokens) / decode p50 (C=1) | **35-38 ms / 11.5 ms per token** |
| Reasoner parity vs CPU FP32 reference (48 teacher-forced steps x 2 prompts) | logit cosine >= **0.99992**; greedy matches except at one 0.012-logit tie |

## What is here

```
model/config.py      Cosmos3Config (from transformer/config.json; tiny() for tests)
model/core.py        pure-tensor MoT math: RMSNorm, interleaved mRoPE, und (causal) / gen (full) layers, GQA attention
model/weights.py     checkpoint -> per-layer PathW (transposed [in, out]); TP shard of heads / FFN / vocab
model/packing.py     joint-sequence packing (vision patchify, sound, action, timestep scatter) as diffusers does it
model/reference.py   Cosmos3Omni: drop-in for diffusers' Cosmos3OmniTransformer.forward, pluggable backbone,
                     und K/V reuse across steps; RefBackbone (CPU); generate_greedy (Reasoner text path)
neuron/launch.py     SPMD launcher: 1 process per logical core, gloo world + lite mesh registry, compiler cwd in tmp
neuron/engine.py     TPEngine: sharded weights, compiled graphs per (kind, shape bucket), und K/V slots, AR caches
neuron/driver.py     rank-0 command broadcast, DeviceBackbone (same contract as RefBackbone), device greedy decode
neuron/device_parity.py   on-device parity + latency for Reasoner and Generator (exits non-zero on failure)
neuron/microbench.py achievable GEMM / exp / all-reduce / weight-streaming rates (speed-of-light inputs)
neuron/generate.py   end-to-end Generator: unmodified diffusers Cosmos3OmniPipeline + the device backbone
engine/pipeline.py   TransformerShim: puts Cosmos3Omni behind the pipeline's transformer slot (no 31 GB load)
bench/capture.py     capture real diffusers transformer calls (CPU) as parity fixtures
bench/ar_fixture.py  Reasoner fixture: chat-templated prompts, greedy tokens + logits from the CPU reference
bench/parity.py      CPU reference vs captured diffusers calls
bench/results/       Scorecard JSON (docs/LEADERBOARD.md) of the headline device runs
docs/                ARCHITECTURE.md, KNOWN_DEAD_ENDS.md, decoded sample images
tests/               Tier-1 CPU tests (tiny synthetic configs; diffusers parity runs when diffusers is installed)
```

## Design

**One layer, two pathways.** Every decoder layer holds two full sets of attention + MLP weights. Und tokens
(the text prompt) attend causally to und tokens; gen tokens (vision latents, sound, action) attend to
`[und keys ; gen keys]` with no mask. Und tokens never read gen tokens, so for a diffusion request the und
tower's per-layer K/V are a function of the prompt alone. diffusers recomputes the und tower in all 70
transformer calls of a 35-step CFG run; here the K/V of each prompt (cond and uncond) are computed once and kept
on the device (`TPEngine.und_kv`, LRU of `KV_SLOTS=4` prompts), and each step runs only the gen tower.
On CPU the same reuse makes the reference 2.9x faster than diffusers (45 s vs 133 s for T2I 256p).

**TP=4 layout.** Per rank: 8 of 32 Q heads and 2 of 8 KV heads (column-parallel q/k/v), 3072 of 12288 FFN
features (column-parallel gate/up), row-parallel o_proj and down_proj, for both pathways (~7 GiB/rank BF16),
plus a 1/4 vocab slice of `lm_head`. Two FP32 all-reduces per layer per pathway (sum in FP32, round once), and
one all-gather for the logits. Norms, mRoPE and the token state are replicated.

**Graphs.** `torch.compile` with the lite native backend, one graph per (kind, static shape), called for every
layer with that layer's weights: `und` (prefill, causal), `gen` (queries chunked by `Q_CHUNK=1024`,
key mask for bucket padding), `dec` (12 decode layers per graph, KV caches written in place), `head`. Und
lengths bucket to 128..2048; gen lengths to 128..2048, then to a multiple of 256 up to 16384 (`GEN_ALIGN`): 480p
x 93 frames = 9360 tokens runs at 9472 (2.66 s/call) instead of a 10240 bucket (3.03 s/call). Launches are
throttled by waiting on the output from 4 launches back (NRT queues ~63 executions per core; 12 overflowed).

**Host side.** Rank 0 builds the joint sequence exactly as diffusers does (text embedding, patchify, proj_in,
timestep embedding, audio / action heads), broadcasts the und / gen hidden states and mRoPE tables to the
other ranks, and applies the final norm + output heads on the returned gen hidden states. `neuron/generate.py`
runs the stock `Cosmos3OmniPipeline` (tokenizer, templates, UniPC, Wan2.2 VAE, audio decoder) with our model in
the transformer slot, so request semantics are diffusers' own.

## Baselines

No Neuron implementation of Cosmos3 exists to compare against (the vLLM-Omni Neuron plugin has no Cosmos3 port,
and the model card publishes no latencies), so the baselines are measured on this host:

- **CPU diffusers**: the stock `Cosmos3OmniTransformer` / pipeline, BF16, on the trn2.3xlarge's 12 host cores (AMX).
- **trn2, no und reuse**: this engine with `--no-und-cache`, i.e. diffusers' algorithm (und tower recomputed in
  every transformer call) on the same TP=4 graphs. Isolates the und K/V reuse from the device port itself.
- **trn2, 1 layer/graph** (Reasoner): decode with one compiled graph per layer (`TPEngine(dec_group=1)`).

| per transformer call (und cached where applicable) | CPU diffusers | trn2, no und reuse | **trn2 (this)** | vs CPU |
|---|---|---|---|---|
| T2I 256p (123 tokens) | 0.95 s | 59 ms | **34 ms** | 28x |
| T2I 480p (449) | 1.83 s | 109 ms | **80 ms** | 23x |
| T2V + sound 480p 17 frames (2044) | 6.75 s | 379 ms | **339 ms** | 20x |
| T2V 480p 93 frames (9436) | 54.9 s | 3.04 s | **2.68 s** | 20x |
| T2I 256p request, 35 steps x CFG 2, denoise | 133 s | 4.41 s | **2.72 s** | 49x |

| Reasoner, C=1 | CPU reference (BF16) | trn2, 1 layer/graph | **trn2 (this)** |
|---|---|---|---|
| decode, per token | ~0.5 s | 15.8 ms | **11.5 ms** |

The und reuse saves 25 ms per call at 256p (the und tower is ~40% of a 256p call) and ~360 ms per call at 93
frames; the latter is more than the und tower's own cost at that prompt length (~25 ms) and is not yet explained.
Against the hardware itself, see the next section.

## Speed of light

Per TP rank (one LNC=2 logical core = 2 NeuronCore-v3), from the Trn2 architecture guide: **158 TFLOP/s dense
BF16** (tensor engine, 79 per core), **~307 G exp/s** (scalar engine, 128 elem/cycle x 1.2 GHz x 2), **~0.75 TB/s
HBM** (3 TB/s per chip / 4). `neuron/microbench.py` measures what compiler-lowered graphs actually reach on this
chip: GEMM [9472x4096]@[4096x3072] **121 TFLOP/s** (76%), exp **159 G/s** (52%), weight streaming (decode GEMV)
**0.43 TB/s** (57%), FP32 all-reduce of [9472, 4096] over the 4 ranks **1.77 ms**, of one token **32 us**.

Work per rank: a pathway is 1.74 G params (3.47 GB BF16) per rank; a gen call over N gen tokens and U und keys
does 2 x 1.74e9 x N projection FLOPs + 36 x 4096 x N x (U + N) attention FLOPs, 36 x 8 x N x (U + N) exps, and
reads the weights once. SOL = max(compute, exp, weight read); "achievable" uses the measured primitive rates
and adds the 72 all-reduces per call serially (they are not overlapped today).

| workload | TFLOP / rank | SOL (spec) | achievable (+ all-reduces) | measured | % of SOL | % of achievable |
|---|---|---|---|---|---|---|
| Gen call, T2I 256p (64 gen tokens) | 0.22 | 4.6 ms (weight read) | 8.1 (10.4) ms | 33.6 ms | 14% | 31% |
| Gen call, T2I 480p (390) | 1.38 | 8.7 ms | 11.4 (16.7) ms | 79.8 ms | 11% | 21% |
| Gen call, T2V + sound 480p 17 frames (1968) | 7.43 | 47 ms | 62 (88) ms | 339 ms | 14% | 26% |
| Gen call, T2V 480p 93 frames (9360) | 45.5 | 288 ms | 377 (503) ms | 2677 ms | 11% | 19% |
| Reasoner decode, per token (3.78 GB und weights + lm_head shard) | ~0 | 5.0 ms | 8.8 (11.1) ms | 11.5 ms | 44% | 96% |
| Reasoner prefill, 31 tokens | 0.1 | 5.0 ms | 8.8 (11.1) ms | ~35 ms | 14% | 32% |

What this says:

- **Generator: 5-9x from SOL, and the primitives are not what limits it.** At 93 frames the achievable split is
  projections 269 ms, attention matmuls 108 ms, exp 160 ms, all-reduces 126 ms, ~0.5 s in all against 2.68 s
  measured. The likely gap is the materialized attention: each 1024-query chunk writes an FP32 score tensor
  [8, 1024, ~9.5k] (311 MB) to HBM and reads it back through softmax, then the BF16 probabilities: on the order of
  300 GB of HBM traffic per call (~0.8 s at the measured 0.43 TB/s) that a fused (flash) NKI attention keeps in
  SBUF. Next after that: BF16 all-reduces (0.93 vs 1.77 ms) overlapped with the following matmul.
- **Reasoner decode is at the compiler's limit (96% of achievable) but at 44% of the spec.** Its bound is weight
  streaming at 0.43 TB/s (8.8 ms) plus 72 serial 32 us all-reduces (2.3 ms). Getting closer to 5 ms needs a
  weight-streaming NKI GEMV / fused layer that reaches the spec bandwidth and fewer all-reduces per layer; FP8
  weights (`Cosmos3-Nano-FP8`) halve the bytes and so the SOL itself (2.5 ms).
- **Small Generator calls and prefill are latency/launch-bound** (14% of SOL at 256p): 36 layer launches plus 72
  all-reduces against a 4.6 ms weight read.

## Accuracy

Fixtures are real `Cosmos3OmniTransformer` calls captured from the diffusers pipeline on CPU (BF16, step 0, cond
and uncond passes). On the T2I 256p call, the CPU references give the BF16 noise floor: our BF16 reference vs
diffusers BF16 rel 1.0e-2, our FP32 reference vs diffusers BF16 1.2e-2 (FP32 reference vs diffusers FP32 on
tiny configs: 5e-7). The device stays in that band:

| fixture (tokens) | vision rel vs diffusers | cos | rel vs FP32 ref | sound rel |
|---|---|---|---|---|
| T2I 256p cond / uncond (123 / 108) | 1.03e-2 / 0.92e-2 | 0.99995 | 1.25e-2 / 1.24e-2 | |
| T2I 480p (449 / 434) | 0.99e-2 / 0.89e-2 | 0.99995 | | |
| T2V + sound 480p 17 frames (2044 / 2031) | 1.08e-2 / 1.00e-2 | 0.99991 | | 0.62e-2 / 0.72e-2 |
| T2V 480p 93 frames (9436) | 1.32e-2 | 0.99981 | | |

End to end (T2I 256p, 35 steps, CFG 6), BF16 rounding is amplified by the sampler, so final latents of any two
BF16 implementations differ: diffusers BF16 and our CPU BF16 reference end 0.46 and 0.47 rel from the FP32
trajectory (0.21 from each other); the device run ends **0.26** from FP32. The decoded images agree
(left to right: diffusers BF16 CPU, our FP32 reference, trn2 TP=4):

![T2I 256p](docs/t2i256_diffusers_fp32_trn2.png)

Reasoner (text only; `bench/ar_fixture.py` prompts, 48 tokens): teacher-forced on the FP32 reference's tokens, the
device's logits have cosine >= 0.99992 with FP32 at every step and the same argmax at 95 of 96 steps. The one
difference (prompt 0, step 35) is a 0.012-logit tie in the FP32 reference itself (" concrete" vs " hard"); free-
running greedy therefore matches FP32 for 35 tokens on prompt 0 and all 48 on prompt 1. The CPU BF16 reference
departs from FP32 on prompt 1 at a 0.0-margin tie (step 38), which the device does not.

## Quickstart

```bash
# Tier-1 CPU tests (no weights, no Neuron; diffusers parity tests run if diffusers>=0.43 is installed)
pip install -e ".[dev,cosmos3_nano]"        # + ".[cosmos3_nano_ref]" for the diffusers parity tests
python3 scripts/check_boundaries.py
pytest -q merlin/serving/cosmos3_nano/tests

# Fixtures (CPU, diffusers): captured transformer calls, Reasoner prompts
M=/path/to/Cosmos3-Nano
python -m merlin.serving.cosmos3_nano.bench.capture --model $M --out t2i256.pt --height 256 --width 256 --frames 1
python -m merlin.serving.cosmos3_nano.bench.ar_fixture --model $M --out ar.pt
python -m merlin.serving.cosmos3_nano.bench.parity --model $M --fixture t2i256.pt     # CPU reference

# trn2.3xlarge (Neuron venv with neuronx-cc 2.28 / libtorch-neuronx-lite on PATH)
export NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182
python -m merlin.serving.cosmos3_nano.neuron.device_parity --model $M --ar-fixture ar.pt \
    --gen-fixture t2i256.pt,t2i480.pt,t2vs480_17.pt,t2v480_93.pt --json report.json
python -m merlin.serving.cosmos3_nano.neuron.generate --model $M --height 480 --width 832 --frames 1 --out out.png
```

The fixtures load the pipeline with `enable_safety_checker=False`: `cosmos_guardrail` is not installed on this
host, and the latent fixtures never reach the video screen. A served deployment should run NVIDIA's guardrail.

## Status against issue #44

- [x] M1: self-contained reference of the MoT backbone (both towers, unified 3D mRoPE, two_way attention,
      sound / action heads, packing), tiny-config CPU tests, diffusers parity (synthetic + real checkpoint).
- [x] M2 (backbone): TP=4 bring-up on one chip; Reasoner text AR (greedy + logit parity); Generator T2I / T2V /
      T2V+sound transformer calls at 256p and 480p, and an end-to-end T2I run through the stock pipeline.
- [ ] Reasoner image / video inputs: `Qwen3VLVisionModel` encoder (+ deepstack) is not ported yet.
- [ ] Wan2.2 VAE and the audio tokenizer run on the host CPU (diffusers); not yet on Neuron.
- [ ] Long 720p video: the pipeline default (720p x 189 frames) is ~44k gen tokens per call, above the 16k
      bucket ceiling; needs an NKI flash-attention gen kernel (attention dominates there).
- [ ] M3: FP8 weights, NKI kernels (gen attention, decode attention), CFG=2 x TP=2 vs TP=4.
- [ ] M4: OpenAI / multimodal serving endpoint, `sim/` cost model (leaderboard scorecard: done).

## Performance notes and next levers

- Generator: fused NKI attention for the gen pathway first (see Speed of light), then BF16 all-reduces
  overlapped with the next projection.
- Reasoner decode: 15.8 ms/token with one launch per layer; 12 layers per graph gives 11.5 ms (one graph for all
  36: 11.7 ms), so launch count is no longer the limit; it now sits at 96% of the measured-primitive bound
  (weight streaming 0.43 TB/s + 72 all-reduces), so the next gains need NKI weight streaming or FP8 weights.
- Weight load: 4 ranks slicing the safetensors directly: 20-55 s with a warm page cache (330 s cold).
