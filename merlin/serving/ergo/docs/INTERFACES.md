# Ergo shared interfaces

Every section has one owner who keeps it current. Read a section before you depend on it; propose changes to its
owner (or in your own section) rather than editing someone else's. Status values: `draft` (may change), `stable`
(change only with notice to dependents).

| section | owner | status |
|---|---|---|
| [Weights format](#weights-format) | weights agent | stable (MXFP4 source, fp8-row-kn) |
| [Reference API](#reference-api) | reference agent | draft |
| [MoE kernel API](#moe-kernel-api) | moe agent | draft (FP8 format decided) |
| [Attention kernel API](#attention-kernel-api) | attn agent | draft |
| [Engine / layout config](#engine--layout-config) | scaffold | draft (code on main) |
| [Engine weights and warm-up](#engine-weights-and-warm-up) | engine2 | draft (code on main) |
| [Service / KV layout](#service--kv-layout) | scaffold | draft (code on main) |
| [Simulator presets](#simulator-presets) | sim agent | draft (TBD) |
| [Device jobs (ergo-bringup)](#device-jobs-ergo-bringup) | scaffold | stable (model mount pending) |
| [Image and CPU tests](#image-and-cpu-tests) | scaffold | stable |

## Weights format
_Owner: weights agent. Status: stable for the MXFP4 source; FP8 default variant `fp8-row-kn` stable unless the MoE
owner asks for another (the converter is parameterized)._ Tools: `tools/inspect_weights.py`,
`tools/analyze_expert_fp8.py`, `tools/convert_experts_fp8.py`; library `ergo/weights/{mxfp4,checkpoint}.py`; tests
`tests/test_weights_fp8.py`. Evidence: `/scratch/models/ergo/meta/` (`inspect_mxfp4.json`, `fp8_analysis.{json,md}`,
`convert_fp8-row-kn.log`, `sha256_check.log`, HF tree/index/headers, the read-only reference code copies).

### Directories (host = job path, mount `ergo-model`)
| path | what | size |
|---|---|---|
| `/scratch/models/ergo/mxfp4` | Amazon-FMR/Ergo @ `746d7568105afa62f08e88f7632cef007897e1be`, 65 shards + config/tokenizer/template; all 69 LFS files sha256-verified, all 80 file sizes match the HF tree | 626.1 GB |
| `/scratch/models/ergo/fp8-row-kn` | default FP8 conversion (below): experts FP8, everything else copied bit for bit | 1134.1 GB (1083.1 GB experts + 51.0 GB copied) |
| `/scratch/models/ergo/meta` | HF metadata + analysis/conversion evidence | small |

### Model structure the weights imply (cross-checked with transformers `modeling_ergo.py` / `configuration_ergo.py` / `conversion_mapping.py` "ergo", and the vLLM recipe text)
- 64 layers. **Global (full-attention, NoPE) layers: 3, 7, 11, ..., 63** (`(i + 1) % 4 == 0`, 16 layers);
  the other 48 are sliding-window (512) layers **with RoPE** (theta 1e6, *interleaved* pairs (2j, 2j+1), angles in
  fp64). `global_attention_scale` is null, so no extra QK scale; softmax scale `head_dim^-0.5`. No attention sinks.
- **Layer 0 is the only dense layer** (non-gated ReLU² MLP, 8192 -> 32768 -> 8192). Layers 1-63 are MoE.
- MoE: router logits = x · `gate_kernel` in fp32 (`gate_kernel` is stored BF16 **[H, E] = (in, out)**), scores =
  sigmoid(logits), top-8 of (scores + `router_bias`) (DeepSeek-style correction bias, selection only), weights =
  scores of the chosen / their sum × sqrt(8). Experts are **non-gated ReLU²** (no gate projection, so nothing to
  interleave): y_e = relu(x W_up,e^T)^2 W_down,e^T, then a **per-route RMSNorm** (no-weight rms_norm, × 
  `expert_output_norm.scale[e]`, fp32) *before* the routing weight; sum over the 8 routes; plus the shared expert
  (ReLU² MLP 8192 -> 8192 -> 8192, then RMSNorm × `shared_expert_output_norm.scale`).
- Attention: `wqkv` [10240, 8192] = rows Q (64 heads × 128) | K (8 × 128) | V (8 × 128); per-head RMSNorm
  `q_norm` / `k_norm` (F32 [128], applied before RoPE); `wo` [8192, 8192].
- Block: residual stream fp32. h = input_layernorm(x) -> attn -> post_attention_norm -> gated residual; then
  ffn_norm -> FFN/MoE -> post_ffn_norm -> gated residual. Gated residual with w = `post_*_residual.scale` (F32 [H]):
  out = sigmoid(w) · branch + sqrt(1 + sigmoid(w)) · exp(-softplus(w) / 2) · residual. RMSNorm eps 1e-12, weights
  applied in fp32.
- Embedding F32 [V, H] (`tok_embeddings`), final `norm` F32, LM head `output` BF16 [V, H] (input cast to BF16,
  logits accumulated in fp32). Tokens: pad 0, eos 1 (generation eos [1, 248]), bos 2.

### Tensors in the MXFP4 checkpoint (1275 tensors; `python tools/inspect_weights.py`)
| tensor | dtype | shape | layers | note |
|---|---|---|---|---|
| `tok_embeddings.weight` | F32 | [262144, 8192] | - | 8.6 GB |
| `output.weight` | BF16 | [262144, 8192] | - | [out, in] |
| `norm.weight` | F32 | [8192] | - | |
| `layers.N.attention.wqkv.weight` | BF16 | [10240, 8192] | 0-63 | [out, in] |
| `layers.N.attention.wo.weight` | BF16 | [8192, 8192] | 0-63 | [out, in] |
| `layers.N.attention.{q,k}_norm.weight` | F32 | [128] | 0-63 | |
| `layers.N.{attention_norm,post_attention_norm,ffn_norm,post_ffn_norm}.weight` | F32 | [8192] | 0-63 | HF: input / post_attention / pre_feedforward / post_feedforward layernorm |
| `layers.N.post_{attention,ffn}_residual.scale` | F32 | [8192] | 0-63 | gated-residual logits w |
| `layers.0.feed_forward.up.weight` / `down.weight` | BF16 | [32768, 8192] / [8192, 32768] | 0 | [out, in] |
| `layers.N.feed_forward.gate_kernel` | BF16 | [8192, 256] | 1-63 | **(in, out)** |
| `layers.N.feed_forward.router_bias` | F32 | [256] | 1-63 | selection-only bias |
| `layers.N.feed_forward.shared_up_proj` / `shared_down_proj` | BF16 | [8192, 8192] | 1-63 | **(in, out)**: y = x @ W (square, so easy to get wrong) |
| `layers.N.feed_forward.shared_expert_output_norm.scale` | F32 | [8192] | 1-63 | |
| `layers.N.feed_forward.expert_output_norm.scale` | F32 | [256, 8192] | 1-63 | per-expert RMSNorm weight |
| `layers.N.feed_forward.up_proj` | U8 | [256, 4096, 4096] | 1-63 | MXFP4 codes, [E, N=I 4096, K/2 = 8192/2] |
| `layers.N.feed_forward.up_proj_scale` | U8 | [256, 4096, 256] | 1-63 | E8M0, [E, N, K/32] |
| `layers.N.feed_forward.down_proj` | U8 | [256, 8192, 2048] | 1-63 | MXFP4 codes, [E, N=H 8192, K/2 = 4096/2] |
| `layers.N.feed_forward.down_proj_scale` | U8 | [256, 8192, 128] | 1-63 | E8M0, [E, N, K/32] |

Bytes: U8 575.0 GB (experts), BF16 41.9 GB, F32 9.1 GB. "BF16 as published": attention, dense layer, shared expert,
router kernel and LM head are BF16; embeddings, every norm / residual-gate / expert-norm vector and the router bias are
F32 (keep them F32: HF keeps them fp32 on purpose).

**MXFP4 encoding (verified):** value[e, n, k] = E2M1[code] × 2^(scale[e, n, k // 32] − 127); byte j of a row holds
k = 2j in the **low** nibble and k = 2j + 1 in the high nibble; E2M1 codes 0-7 = {0, .5, 1, 1.5, 2, 3, 4, 6}, 8-15 the
negatives. Blocks run along K (the input / contracted dim); the packed tensors are the transpose of the BF16
checkpoint's (in, out) experts. Verified by dequantizing layer 1 expert 0 against Amazon-FMR/Ergo-bf16 (Pearson 0.993
with low-nibble-first vs −0.05 high-first). Observed E8M0 range: up 94..126, down 105..126; no NaN (255) scales; no
−0 codes; no all-zero blocks in the sampled experts.

### FP8 conversion: exactness analysis (`fp8_analysis.md`, all 63 MoE layers)
FP8 = E4M3 bytes (torch `float8_e4m3fn`) with |w| ≤ 6·2^5 = 192, so the bytes mean the same on Trainium (IEEE-style
e4m3, max 240, exponent 15 = inf/nan) and on CPU: no `to_trn_e4m3` halving needed. Each scale group gets the
power-of-two scale 2^(g − 132), g = max exponent of the group's non-zero 32-blocks; a block with exponent g − d is
stored as E2M1 · 2^(5 − d). Since E2M1 values have ≤ 2 significant bits, this is **bit-exact iff d ≤ 13**
(lowest bit 2^(4−d) ≥ 2^−9, the e4m3 subnormal step); beyond that values round to nearest even / flush.

Measured exponent spread d over all 63 × 256 experts (all blocks; tensor counts of blocks with d > 13):
| granularity | up_proj max d | down_proj max d | frac blocks d > 13 (down) | sampled error (4 experts × 63 layers) |
|---|---|---|---|---|
| b32 (per 32 along K) | 0 | 0 | 0 | exact |
| b128 (per 128 along K) | 8 | 17 | 2.5e-7 | exact on samples |
| b512 | 8 | 18 | 5.4e-7 | exact on samples |
| **row (per output channel)** | **8** | **18** | **8.0e-7** | exact on samples |
| expert (per tensor) | 29 | 19 | up 1.8e-2 | up: rel-Fro 3.9e-5, 1.5% of values changed |

up_proj is exact at every granularity except per-expert. down_proj rows with d > 13 occur only in layers 5 (max 14),
61 (18) and 62 (18): a few rows whose smallest blocks are 2^14+ below the row max. The full conversion's per-tensor
verification (below) gives the actual error.

### Default variant `fp8-row-kn` (why)
- **row**: one fp32 scale per output feature, so a kernel accumulates the whole K reduction in PSUM and applies one
  per-partition multiply at the end (GLM's 128×128 block scales cost a VectorE scale-accumulate per 128-K tile —
  the busiest unit in its decode kernel). Exact for every up_proj and all but ~1e-6 of down_proj blocks.
  For up_proj, relu(s·z)^2 = s^2·relu(z)^2 (s > 0), so the up scale can even be folded into the down input.
- **kn**: per expert [K, N] (input-major), the form the GLM FP8 kernels DMA (K = partition dim, contiguous N rows).
- This is exactly the format the MoE owner decided ("MoE kernel API" > "Expert weight format": `up` [256, H, I],
  `up_scale` [256, I], `down` [256, I, H], `down_scale` [256, H], fp32 power-of-two scales 2^(max e_b − 5)).
- If the MoE owner wants another target: `--gran b32|b128|b512|row|expert --layout nk|kn --scale-dtype f32|e8m0`.

Files in `/scratch/models/ergo/fp8-<gran>-<layout>/`:
| file | tensors |
|---|---|
| `experts-LLL-up.safetensors` | `layers.L.feed_forward.up_proj_fp8` F8_E4M3 **[256, 8192 (K=H), 4096 (N=I)]**; `layers.L.feed_forward.up_proj_fp8_scale` F32 **[256, 4096]** |
| `experts-LLL-down.safetensors` | `layers.L.feed_forward.down_proj_fp8` F8_E4M3 **[256, 4096 (K=I), 8192 (N=H)]**; `..._fp8_scale` F32 **[256, 8192]** |
| `layer-LLL.safetensors` | every non-expert tensor of layer L, original name / dtype / bytes |
| `globals.safetensors` | `tok_embeddings.weight`, `norm.weight`, `output.weight` |
| `model.safetensors.index.json`, `config.json` | `quantization_config` = `{"quant_method": "ergo_fp8_experts", "gran", "layout", "shift", "scale_dtype"}` |
| `fp8_manifest.json` | variant, source revision, tool commit, per-file sha256/bytes, per-tensor error stats, timing |

Dequant: W[e][k, n] = fp8[e, k, n] × scale[e, n] (row/kn); generally see `ergo/weights/mxfp4.py` (`decode_fp8`).
Scale shapes per granularity: nk → [E, N, K/G], kn → [E, K/G, N], row → [E, N], expert → [E].
Reference-requested API: `ergo.weights.fp8.FP8ExpertReader(dir).dequant_expert(layer, e) -> (up [I, H], down [H, I])`
fp32 ([out, in]). Loader: `ergo.weights.checkpoint.Checkpoint(path)` (`.experts(L, proj, slice)`, `.get(name)`,
`.expert_weight_f32(L, proj, e)`, `is_global_layer(i)`); works for both the MXFP4 and FP8 directories.

### Conversion run `fp8-row-kn` (2026-12-02)
`python tools/convert_experts_fp8.py --gran row --layout kn --workers 28 --threads 5` (host venv
`/scratch/venvs/ergo-weights`, torch 2.15 CPU): **46 min wall** on a node shared with another 70-core CPU job, peak
RSS 21.7 GB per worker; reads 626 GB, writes 1134.1 GB (201 files). Every expert tensor verified against the exact
MXFP4 dequant while written:
- **123 of 126 expert tensors bit-exact** (all 63 up_proj, 60 of 63 down_proj).
- Not bit-exact: `down_proj` of layer 5 (201 values changed, 3.5e-8 of non-zeros), 61 (80,534; 1.3e-5) and
  62 (100,380; 1.5e-5); mostly tiny values flushed to 0. Worst tensor: relative Frobenius error 3.2e-7, max abs error
  7.6e-6 = 5.1e-6 of the tensor's max |w|. Far below BF16 activation rounding (2^-9 relative).
- Non-expert tensors copied bit for bit (test `test_converted_checkpoint_matches_mxfp4`); index has all 1275 names.
- Deterministic: re-running a tensor with the committed code gives the same sha256 as the manifest (checked on
  `experts-062-down`, the most inexact one).
- Disk: /scratch now holds mxfp4 (626 GB) + fp8-row-kn (1134 GB). Another variant costs ~1.13 TB (b32/b128/b512 kn)
  — ask before producing one.

### Per-rank shards and the loading API (`ergo/weights/shard.py`, `tools/preshard.py`, `ergo/weights/pagecache.py`)
**Files.** `python tools/preshard.py --layout <preset | json | c32-v0>` writes the shards (deterministic) into a
shared pool, `/scratch/models/ergo/shard-pool/`. Pool files are named by content, so a layout reuses whatever another
layout already wrote. The layout's own directory, `/scratch/models/ergo/shards-<layout>/`, holds only `shards.json`.
- `common.safetensors` (0.28 GB, replicated): per layer `L{i}.norm.{attn,post_attn,ffn,post_ffn}`,
  `L{i}.gate.{attn,ffn}` (F32 residual-gate logits), `L{i}.moe.router` [8192, 256] BF16 + `.router_bias`,
  `L{i}.shared.norm`, plus `head.norm`.
- `attn-tpT-of-N.safetensors` = `attn_ref.shard_weights(tp=N, rank=T)` for all 64 layers: `L{i}.attn.wqkv`
  [8192, (64/N + 2)·128] / `.wo` [64/N·128, 8192] BF16 and `.q_norm` / `.k_norm` F32. Every DP / CP group loads
  the same file.
- `dense-rI-of-N.safetensors`: `L{i}.shared.up` [8192, 8192/N] / `.down` [8192/N, 8192] and `L0.dense.up`
  [8192, 32768/N] / `.down` [32768/N, 8192], all BF16, input-major.
- `lm-rI-of-N.safetensors`: `head.lm` [8192, 262144/N] BF16, input-major, holding vocab rows [I·V/N, (I+1)·V/N).
- **Routed experts are never copied.** Under EP, rank r holds the experts [ep·E_L, (ep+1)·E_L), read as a
  contiguous row slice of `fp8-row-kn` `experts-LLL-{up,down}`; the expert-norm rows come from `layer-LLL`.
  Under expert-TP (`moe_tp > 1`, e.g. `v1-c1` = EP8 × ETP8: 32 experts per rank, I_l = 512) the entries also carry a
  strided slice `sl = [dim, start, stop]`:
  - `up` [32, 8192, 512]: columns of [E, H, I].
  - `up_scale` [32, 512]: columns.
  - `down` [32, 512, 8192]: rows of [E, I, H].
  - `down_scale` [32, 8192] and the expert norm stay whole.

  These are read through mmap, so the 8 ranks of a TP group share the page cache and no 1.1 TB copy is needed.
- Layouts built so far (each 64 ranks, all ranks equal):

| layout | per rank | pool files written / reused | time |
|---|---|---|---|
| `c32-v0` | 19.975 GB | 137 written (41.9 GB) | 12 s |
| `v1-c32` | 18.901 GB | 16 written (21.5 GB) / 129 reused | 8.5 s |
| `v1-c1` | 19.017 GB | 0 written / 145 reused | 0.8 s |

  The whole pool is 60 GB.

**Load** (in each rank process): `w = load_rank(shard_dir, rank, device=rt.device(0), prepare=None, names=None)
-> {name: tensor}`.
- Reader threads copy each entry from the file's mmap into a CPU buffer. Copying from the page cache (file THPs) into a
  reused buffer runs at 7.7 GB/s per thread, against 1.8 GB/s for preadv into a freshly allocated buffer.
- The calling thread `.to(device)`s it. With a device and no `prepare`, buffers come from a pool of
  queue_depth + readers and go back once `.to()` returns (it is a blocking copy; `bench_load` verifies bit-exact
  samples).
- `prepare(layer, {name: cpu tensor})` re-layouts a layer on the CPU first, e.g. MoE `kernel_args`; with it,
  buffers are not pooled.
- `HostEmbedding(fp8_dir).gather(ids) -> [T, 8192] fp32` reads the mmap'd F32 table. Each rank process gathers its
  own rows per step.

**Measured.**
- Device, j73 (c32-v0, 64 ranks, older fresh-buffer reader): the whole model is in HBM in **80 s** (16.0 GB/s
  aggregate). Per rank 49-74 s; each rank's `.to()` time adds up to about 45 s (0.44 GB/s per rank, about 28 GB/s
  aggregate). All ranks passed the bit-exact checks.
- HBM per logical core, from the sysfs `peak` counters (`present` stays near 0 on driver 2.31):
  - `tensors.peak` 19,975,827,456 B vs 19,975,175,168 B planned.
  - The runtime adds 13.4 MB per core (6.4 MB on each physical core of the LNC2 pair). No NEFF was loaded.
- Free per core: v0 25.77 − 19.989 = 5.78 GB; v1-c32 25.77 − 18.914 = 6.86 GB, before activations, workspace and KV.
- Host-side reload of v1-c32 (64 rank processes, `device="discard"`, new pooled mmap reader, node loaded by other
  jobs, load average ~180):

| source | wall | aggregate |
|---|---|---|
| NVMe, cold (after `pagecache drop`) | 102 s | 11.9 GB/s |
| warm page cache | **19.7 s** | 61.5 GB/s |
| v1-c1 strided expert-TP, warm | 22.5 s | 54.2 GB/s |
| `pagecache warm` prefetch from NVMe | 103 s | 10.9 GB/s |

  The RAID0 of 4 NVMe drives tops out at about 11-12 GB/s, so a cold reload is about 100 s however it is read.

**Steady-state reload path (proposal).**
1. Pre-shard once per layout. The pool plus the fp8 experts are about 1.13 TB, shared by every layout.
2. Keep the active layout's bytes warm: `python -m ergo.weights.pagecache warm shards-<layout>` (about 100 s from
   NVMe, once per host boot or after eviction), then check with `status`. A reload then reads RAM: about 20 s host
   side. The device side was measured at about 28 GB/s aggregate H2D with the old reader, a ~45 s floor; one
   device job with the pooled reader would confirm it.
3. **Don't pin the weights** (hugepage shm or mlock). The page cache is reclaimable, so the host KV tier and other
   anonymous memory take priority automatically. While the engine runs, the weights are resident in HBM and the warm
   copy only matters for the next reload. If the KV tier needs the RAM (the sim's v1 plan uses up to ~23 GB/core,
   ~1.5 TB), the kernel evicts weight pages and the next reload falls back to NVMe (about 100 s). Re-run `warm` in
   idle time.
4. Truncated or synthetic models for development (operator steer). `load_rank(names=...)` loads a subset of layers
   or experts from the same shards.

## Reference API
_Owner: reference agent. Status: draft (stable once the golden data is frozen)._ Exact math: [docs/MODEL.md](MODEL.md).

- **Layer kinds**: global (full causal, **NoPE**) iff `(i+1) % 4 == 0` -> layers 3, 7, ..., 63; all others local
  (window 512 keys incl. self, interleaved RoPE theta 1e6). Layer 0 dense ReLU^2 MLP (32768), layers 1..63 MoE.
  `ErgoConfig.is_global(i)`, `.is_moe(i)`, `.global_layers`.
- **Package** `ergo/reference` (pure PyTorch, CPU; no transformers):
  - `config.ErgoConfig.from_model_dir(dir)`; `tiny_config()` for tests.
  - `weights.Checkpoint(dir)` (zero-copy mmap of the safetensors, checkpoint tensor names), `mxfp4.dequant(q4, s)`
    (exact; OpenMP C fast path compiled on first use, torch fallback, bit-identical).
  - `model.ErgoReference(dir, experts=None, act_bf16=False, kv_dtype=fp32)`:
    `forward([(ids, state), ...], rows=["last"|"all"|range])` -> list of fp32 logits (layer-wise over all rows of all
    sequences; state = `SeqState` KV cache, advanced in place; prefill and decode are the same call);
    `generate(prompts, max_new, ...)` (batched greedy, per-step top-8 + margin);
    `teacher_force(prompt_ids, cont_ids)` (one multi-row forward). fp32 activations/accumulation, exact weights.
    `act_bf16=True` rounds activations at transformers' bf16 points (estimate of bf16-serving drift).
  - `experts.expert_source(spec)`: `mxfp4` (oracle), `fp8:b128` / `fp8:row` (stand-in E4M3 re-encode with
    power-of-two scales), `fp8file:<dir>` (the weights workstream's converted experts through
    `ergo.weights.fp8.FP8ExpertReader(dir).dequant_expert(layer, e) -> (up [I, H], down [H, I]) fp32` — requested API).
  - `tokenizer.ErgoTokenizer(dir)`: `encode` (no BOS), `decode`, `render(messages, tools=, enable_thinking=)` and
    `apply_chat_template` — the HF chat_template.jinja in a jinja2 sandbox configured like transformers.
  - `synthetic.write_checkpoint(dir, cfg)`: random weights in the exact checkpoint format (MXFP4 experts).
- **Golden data** `ergo/reference/golden/` (`make_oracle.py short|long|compare`): JSON per record with `prompt_ids`,
  `output_ids` (greedy), `margins`/`topk_ids`/`topk_vals` (greedy pass) and `argmax_tf`/`margins_tf`/`topk_*_tf`
  (teacher-forced pass of the same tokens as one multi-row segment); long records add `answer`, `answer_found`.
  `<dir>_hashes.json` = sha256 per record file. Records: `oracle/` 5 chat prompts (france, code_fib, reason_train,
  agent_tool, agent_followup; 690 positions, tiers A 628 / B 43 / C 19); `long/` d16k_needle, d16k_rid,
  d64k_needle, d200k_needle (all answers found; reasoning block closed, answer opening appended to the prompt).
  `compare/`: FP8 stand-in and bf16-activation flip counts (see docs/MODEL.md "Numerical sensitivity").
- **Tiers** (GLM `-ax` convention, nats): judged margin `m = min(margins[i], margins_tf[i])` where both passes agree on
  the token, else tier C. Tier A `m >= 1.5`: no flip allowed; tier B `0.5 <= m < 1.5`: a few flips allowed (task sets
  the count); tier C: report only. Long records: the output must contain `answer`.
- **CPU cost** (fp32, 96 threads, host shared with other agents at load 70-190; one sample each):
  short prompts: batched greedy decode of 5 sequences 2.95 s/step (1 sequence 1.4-2 s/step); teacher-forced
  1130 rows in one forward 130 s. 16k prefill 1188 s (71 ms/token), decode at 16k 1.7-2.2 s/step. 64k prefill
  7391 s (113 ms/token; global layers ~300 s each with the old bmm attention, now ~8x faster with fused SDPA,
  a 64k teacher-forced forward with SDPA took 5495 s while sharing the host with the 200k run), decode at 64k
  3.5-4.3 s/step. 200k prefill 15508 s (4.3 h, 77.5 ms/token, SDPA), decode at 200k 14 s/step. Local layers cost ~0.8 ms/token
  (linear), MoE expert dequant ~1.5-3 ms per expert, decode rows use a fused MXFP4 GEMM (no dequant).
- Run: host venv `/scratch/ergo-cpuenv` (torch 2.15 CPU, tokenizers, jinja2, safetensors), 96 threads; never in a
  device job. Tests: `python -m pytest -q ergo/reference` (also inside `ergo-dev:local`).

## MoE kernel API
_Owner: moe agent. Status: draft (2026-12-02). The FP8 format below is **decided** (weights: convert to it); the
kernel signatures are v0 and will be refined as the kernels land (`ergo/neuron/ops/moe*.py`, notes in
`ergo/neuron/ops/moe.md`)._

### Model math (from `meta/huggingface_transformers_modeling_ergo.py`; the reference agent's docs win if they differ)
Layer 0: dense MLP. Layers 1..63: MoE = routed experts + shared expert. **No gate projection, no SiLU**: every FFN is
`down(relu(up(x))**2)` ("relu2").
- Router (`ErgoTopkRouter`): `logits = x.float() @ gate.float()` ([T, 256] fp32; gate is BF16 in the checkpoint, so the
  products are exact in fp32), `s = sigmoid(logits)`, `ids = topk(s + bias, 8)` (bias = `e_score_correction_bias`,
  "deepseek" strategy, used for selection only), `w = s[ids] / (sum(s[ids]) + 1e-20) * sqrt(8)` (renormalized, then
  scaled), then **`w` is rounded to BF16** (`.to(hidden dtype).float()`).
- Routed expert e on a route (token t, weight w): `y = down_e(relu(up_e(x_t))**2)` (BF16 in the reference),
  `o = bf16(rmsnorm_fp32(y) * expert_norm[e])` (eps 1e-12, the norm is per route, **before** the weighted sum),
  routed `= bf16(sum_k w_k * o_k)` (fp32 sum).
- Shared expert: `bf16(rmsnorm_fp32(down(relu(up(x))**2)) * shared_norm)`, intermediate 8192, BF16 weights.
- MoE out = routed + shared (BF16), then the layer's `post_feedforward_layernorm` (not part of the MoE ops).
- Dense layer 0: `down(relu(up(x))**2)`, intermediate 32768, BF16, no norm.

### Expert weight format (decided; the weights agent converts the MXFP4 checkpoint to this)
Per MoE layer, canonical (unsharded) arrays:

| array | shape | dtype | meaning |
|---|---|---|---|
| `up` | [256, 8192 (H), 4096 (I)] | FP8 E4M3 bytes | **input-major** (`h = x @ up[e]`), i.e. the checkpoint's `up_proj` [E, I, H] transposed |
| `up_scale` | [256, 4096 (I)] | fp32 | one scale per **output channel**: `W_up[e, :, i] = up[e, :, i] * up_scale[e, i]` |
| `down` | [256, 4096 (I), 8192 (H)] | FP8 E4M3 bytes | input-major (`y = h @ down[e]`) |
| `down_scale` | [256, 8192 (H)] | fp32 | per output channel |
| `expert_norm` | [256, 8192] | fp32 | checkpoint `expert_output_norm.scale`, used as the RMSNorm weight (docs/MODEL.md) |
| `router_gate` | [8192, 256] | bf16 | checkpoint `gate_kernel` ([H, E]: `logits = x @ router_gate`) |
| `router_bias` | [256] | fp32 | checkpoint `router_bias` |
| `shared_up`, `shared_down` | [8192, 8192] each | bf16 | input-major ([in, out]) = the checkpoint's x @ W layout (docs/MODEL.md) |
| `shared_norm` | [8192] | fp32 | |
| dense layer 0 `up`, `down` | [8192, 32768], [32768, 8192] | bf16 | input-major (checkpoint `feed_forward.up.weight` is [out, in]) |

- **FP8 encoding: Trainium E4M3** = IEEE-style e4m3 (bias 7, max 240, exponent 15 is inf/nan). For |v| <= 240 its
  bits are the same as torch `float8_e4m3fn`, so produce `float8_e4m3fn` values and require |v| <= 240.
- **Scales: per output channel, power of two.** For channel c with per-32 E8M0 block exponents e_b (value
  `fp4 * 2^e_b`), use `scale = 2^(max_b e_b - 5)` (the largest FP4 magnitude 6 maps to <= 192 <= 240) and
  `fp8 = fp4 * 2^(e_b - (max_b e_b - 5))`. This is **exact** whenever every block of the channel has
  `e_b >= max_b e_b - 13` (FP4's 0.5 then lands on e4m3's smallest subnormal step 2^-9 or above). Measured on layers
  1/30/63, up and down, 16 experts each (every 17th): **0 inexact elements, relative error 0** (per-32, per-128 and
  per-channel scales are all exact there; 128x128 blocks are *not*: ~3-10 % inexact). The converter must check
  every channel and report (and round to nearest even) any inexact element.
- Why per channel: a scale that is constant along the contraction dim lets TensorE consume the FP8 bytes directly
  (no dequant), and the scale is one multiply per output element at PSUM evacuation (folded into the activation
  instruction). Per-32 / per-128 contraction-block scales would need a matmul per block plus fp32 partial adds
  (GLM's decode kernel cost). Scale bytes: 48 KiB per expert (0.07 % of its 64 MiB of FP8).
- Size: 64 MiB FP8 per expert, **16 GiB per MoE layer, 1.01 TiB for 63 layers** (+ 0.8 GB scales): the experts
  alone are 66 % of the node's 1.5 TiB HBM, so every core holds 1/64 of the experts (EP64-equivalent memory).
- Sharding is the loader's job (`ergo/neuron/ops/moe_layout.py`, to come): expert-parallel shards are whole experts
  `[E_L, H, I]`; expert-TP shards slice I (`up[:, :, I-slice]`, `down[:, I-slice, :]`, `up_scale[:, I-slice]`, and
  `down_scale` stays whole) and are made contiguous per core at load time.

### Kernels (all take activations BF16 and accumulate fp32; `ergo/neuron/ops`, notes in `moe.md`)
Weights on disk: the weights agent's `/scratch/models/ergo/fp8-row-kn/experts-<LLL>-{up,down}.safetensors`
(`layers.L.feed_forward.{up,down}_proj_fp8` F8_E4M3 [256, 8192, 4096] / [256, 4096, 8192] input-major, `*_fp8_scale`
F32 [256, 4096] / [256, 8192] per output channel) **is exactly the format above** (agreed). Load-time kernel layouts
from it: `moe_layout.kernel_args(up, up_scale, down, down_scale)` (kb-blocked up, squared up scales per partition).

- **EP decode (the C32 layout: EP64, all-gather dispatch) — `moe_ep_nki.moe_ep_decode`** (+ `moe.ep_tables`):
  input = the all-gathered tokens `x_all [T+1, H]` bf16 (T <= 128, last row zero) and the router's `ids / w [T, 8]`
  (bf16-exact weights); output = this core's **per-token routed partial `[T, H]` fp32** (0 for tokens without a
  local route), ready for the world reduce-scatter (fp32 sum, then bf16 + shared expert). Everything per route is
  inside: row gather, FP8 FFN (LNC2 programs split I), cross-program sum, down scale, per-route RMSNorm, expert norm,
  bf16 rounding, route weight, token sum. `ep_tables(ids, w, local_experts, RC, G)` builds the item tables with
  static-shape torch ops (device friendly): one item per local expert (Tb = T), active experts first,
  RC = min(128, E_L*T) compact route rows.
- **EP prefill (EP64, all-gather dispatch) — `moe_prefill_nki.moe_ep_prefill`** (+ `moe.ep_prefill_tables`):
  input = the all-gathered chunk `x_all [T+1, H]` bf16 (any T, e.g. 16384) and this core's local routes as 128-slot
  items (expert-sorted, `item_e [W, 1]`, `item_src [W, 128]` token rows, `n_items [2, 1]` per program); the two LNC
  programs take alternate items and compute the whole expert (no cross-program sum); fused down scale, per-route
  RMSNorm, expert norm. **Output = per-route rows `o [W, 128*H]` bf16** (slot (j, s) -> row j*128+s; pad slots hold
  garbage), NOT route-weighted and NOT token-summed: the combine computes `sum_k w_k * o_k` in fp32
  (`moe.ep_prefill_combine_ref`). Combine options for the engine/collectives (scaffold + sim to choose):
  (A) all-to-all of the o rows (bf16, ~T*8/64 routes x 16 KiB per core: ~32 MiB/core/layer at T = 16k) to the
  token's owner DP group, owner-side weighted sum; (B) local scatter into a dense per-token fp32 partial [T, H]
  (512 MiB/core/layer at T = 16k: zero-init + scatter-add + an fp32 reduce-scatter of 512 MiB) - (A) moves ~16x
  fewer bytes; option A's owner-side sum is `moe_combine_nki.route_owner_sum(o [T, 8*H] bf16, w [T, 8]) -> [T, H] fp32`
  (perf-sim ~100 us per 256 tokens per core: split a DP group's 2048 tokens over its 8 cores). CPU: simulator tests
  and BIRSim at H 8192 / I 4096 (rel 1.5e-4); perf-sim 363 us per program-item
  (two items in flight per core -> ~145-180 us per 128-row item expected on device, like j17's 158 us).
- **Expert FFN, generic items — `moe_ffn2_nki.expert_ffn`**: work items (local expert shard x Tb rows), output the
  per-route fp32 partial `y [nprog*W, Tb*H]` WITHOUT the down scale; used for expert-TP shards (the TP group sums
  y, then `moe.route_combine`), prefill tiles (Tb = 128) and BF16 shared-expert / dense shards.
- **Router — `moe_router_nki.ergo_router(x, gate_blocked, bias_rep)`** -> `(w [T, 8] fp32 bf16-exact,
  ids [T, 8] int32, aff [T, 256] dense)`, T <= 128; gate in `moe.router_gate_blocked` layout (bf16, 4 MiB/layer,
  replicated). (nkilib `deepseek_v3_router` with `moe.ROUTER_KERNEL_KW` is equivalent but needs fp32 weights.)
- `moe.route_combine` (torch, reference semantics) — slow on device (j23: 72 us at 8 routes); the EP kernel makes it
  unnecessary for EP, an NKI version for expert-TP is next.
- **Prefill combine option A (decided)** — `moe.prefill_a2a_tables(ids, w, owner, rank, E_L, world, C, item_e,
  slot_tok, local_experts, own_tokens)` gives every rank, from the all-gathered routing alone (no metadata exchange),
  its `slot_dst` (row of each local route slot in its all-to-all send buffer `[world*C + 1, H]` bf16, block d = rows
  for rank d, last row = dump) and, for the tokens it owns, `gidx` / `w_own [T_own, 8]` into the receive buffer
  `[world*C, H]` (block j = from rank j). Flow per MoE layer: `moe_ep_prefill(..., slot_dst, send_rows=world*C)` ->
  `coll.a2a(send[:world*C], "moe_ep")` -> `route_owner_sum_gather(recv, gidx, w_own)` -> [T_own, H] fp32 (+ shared
  expert, then the owner's rows go back into the residual stream). C = routes per (src, dst) pair capacity (mean
  T*8/world^2, e.g. 32 at T 16k / world 64; take 2-4x); `overflow` flags a pair over C (rerun with a larger C).
  End-to-end 4-rank simulator test: `test_moe_prefill_nki.py::test_prefill_option_a_end_to_end_sim`.
- Collective volumes implied: EP decode/prefill = all-gather of the T token rows (bf16, T x 16 KiB) + reduce-scatter
  of the fp32 partial (T x 32 KiB per core, fp32 on purpose: cross-rank sums in fp32). Expert-TP adds the per-route
  partial sum inside the TP group (routes x 32 KiB fp32) before the norm. Nothing in the kernels changes the
  all-gather volume the simulator assumed.

### NKI rules learned (all kernel agents)
- **Both LNC programs of a kernel must run the same number of loop trips** (j181 / j185 / j188 / j190: the option-A
  prefill kernel, items alternating between programs, hung on device with nrta status=5 whenever the programs' item
  counts differed - [1, 0], [3, 2] - and ran with [1, 1], [2, 2], [3, 3], full items included; the NKI simulator
  does not catch it). The prefill tables now give each program ceil(n / 2) items (an odd n adds a pad item). This
  was the j172 "prefill-B1-n128" warm-up hang (an odd item count on some rank), not capacity or compile time.
- **A kernel that returns ONE tensor returns it bare, not as a 1-tuple**: `wrap_nki` hands a 1-tuple back as a bare
  tensor on device but as a tuple in the CPU simulator, so `(y,) = k(...)` / `k(...)[0]` silently take row 0 on
  device (j130). `moe_ep_decode` returns `out` [T, H] (finish) or the plane [RC+1, H] (finish=False);
  `moe_device.moe_decode_ep` returns `out`; `moe_ep_prefill` / `route_owner_sum*` return their one tensor.
  The whole-step C32 region's "MoE output shape (8192,)" (attn j137/j141) was this: `mk[2](...)[0]` -> drop the `[0]`.
- **A [1, 1] tensor computed inside a region and read only by an NKI kernel is read wrong on device** (j114 root
  cause, bisected j134/j138, fixed j142): `ep_tables_dev`'s n_iter [1, 1] int32 -> garbage trip count -> hang /
  "vector DGE out-of-bound". Passing the same value as a region input, also returning it from the region, or making
  it [1, 128] / [34, 1] all work; `n_iter + 0` or returning another table does not. `ep_tables_dev` now returns
  n_iter [1, 128] (`moe.NI_W`; the kernel reads entry (0, 0)). Avoid tiny in-region-computed kernel inputs.
  j142: `moe_device.moe_decode_ep` in one region (engine config: E_L 32, 8-row bucket, 3 live, RC 64, long-run
  layouts) rel err 1.4e-5; the C1 layer with the router kernel in the region runs too (below).
- Kernels return no scratch / unused outputs (hygiene): `moe_ep_decode` no longer returns its compact planes;
  `ergo_router` returns `(w, ids)` (`with_aff=True` adds the dense affinities).
- **One multi-matmul PSUM accumulation group per PSUM bank at a time.** BIRSim (and so the device) gives wrong sums
  when a second `accumulate=True` group lives in the same 2 KiB bank, even when the groups run one after the other;
  the NKI CPU simulator does NOT catch it (moe j99-era debugging: `moe_ep_nki._item_ws1`). Give each accumulation
  group its own full-bank PSUM tile (`nl.ndarray((P, 512), f32, buffer=nl.psum)`); single-matmul groups
  (`accumulate=False`) may share a bank.
- **A loop body is re-traced per iteration by the CPU simulator** (`nl.fori_loop`), but traced once by the
  compiler: never derive buffer slots from a Python counter that keeps running across iterations (ring slots must
  be a function of the in-body index), or simulator and device disagree.
- **`-1` vector-offset rows are skipped only if the address falls outside the tensor**: inside a larger tensor
  (planes stacked in one buffer) it addresses the previous plane's last row (GLM round 15, again here) - use one
  tensor per plane.
- **Create constants on the input's device** in torch code that runs inside a compiled region (`torch.arange(...,
  device=x.device)`); CPU constants break the graph (j90/j94).
- Weights-stationary matmuls against a 1-2 column moving operand were 2x SLOWER on device than streaming the
  weights as the moving operand (j99), although perf-sim predicted the opposite: measure, do not trust perf-sim
  for such choices.

### Measured kernel times (for the simulator)
Device time (NRT system profile, median of 20 calls) of one call on **one LNC2 logical core**, random FP8 weights,
`ergo-bringup` jobs j7 / j13 / j14; rows in `results/moe/<job>_*.jsonl`; notes in `ergo/neuron/ops/moe.md`.
A call = `t_call + sum over its work items of t_item`; a work item = one local expert (shard) x up to Tb rows; the
time does not depend on Tb for Tb <= 32 (+-3 %). Whole-expert weights = 64 MiB per item; an expert-TP shard of width
I_l streams `2 * 8192 * I_l` bytes per item.

**EP64 decode, fused kernel `moe_ep_decode` (allrows mode; the C32 layout's MoE op; j38 / j44 / j45, wall clock
by repetition slopes):** one call = `base + n_active * t_item`, n_active = active local experts (0-4), T <= 64:
- t_item = **150-158 us** per active local expert (64 MiB of FP8; TensorE floor ~122 us).
- base (j45, after the epilogue cut) = 130-200 us **wall**, of which ~75-85 us is the per-launch wall floor (a 14 us
  router kernel measures 86-101 us wall at reps 1) -> **on-device base ~50-120 us, typ. ~70 us**: the epilogue's
  post-barrier part is 34-47 us (`route_finish` slope, j45; was 55-78 us before the prep moved to kernel start), the
  rest is per-call setup. No HBM zero-init any more (only valid route rows are gathered).
- Output = the per-token fp32 partial for the world reduce-scatter. Correct on device (rel err <= 3e-4, T 1-64,
  1-4 active).
- For the sim at C32: busiest core (4 active) ~ 4 x 155 + ~70 = **~690 us per layer** (device est.).

**Router `ergo_router` (j45, slope over in-kernel repeats):** 14-16 us per call for T 1-64, 19 us at T 128 (+ the
launch floor if it is its own region: keep it in the MoE layer's region).

**EP64 prefill, `moe_ep_prefill` (j74, wall clock, one core, uniform top-8 routing):** **166-182 us per 128-row item**
(per-item slope over a repeated item list), call overhead ~0.1 ms. T = 2048 / 8192 / 16384 all-gathered tokens ->
4 / 10 / 18 items (242 / 1084 / 2055 local routes) -> 0.84 / 1.95 / 3.29 ms per call. A prefill layer's routed MoE on
the busiest core ~ ceil-sum of its experts' 128-row tiles x ~175 us.
**Option-A prefill region at world 8 (bringup8 shapes: R 1024, E_L 32, C 512, W 48, host tables; j136/j140,
`repro_j93_world`):** the engine's `moe_post_prefill_body` (prefill kernel -> all-to-all -> owner sum -> all-gather
-> perm + shared expert + norms) **compiles in 6-7 s** (rank 0, native_precompile) and runs **11.6-12.0 ms** per layer
(torch MoE path: ffn_moe ~60 ms, j66); kernel + a2a + owner sum alone 8.6-10.5 ms; routed rows vs fp32 reference
rel err 2.3e-4. Every piece compiles in 2.6-6.7 s, so j93's 60+ min stall was not this region's compile (that run
used the stale path below). Fixed with it: the prefill kernel read the q-blocked down layout that `ep_layer_weights`
builds for whole experts as the plain layout (scrambled down weights in the engine's NKI prefill); `moe_ep_prefill
(dn_qb=True)` now reads it and the engine body passes `dn_qb=bool(L["lr"])`.
**Option-A combine, owner side (`route_owner_sum`, j74):** 256 tokens x 8 routes: 0.22 ms wall (~0.14 ms device est.),
2048 tokens: 2.0 ms -> split a DP group's tokens over its 8 cores. (`route_owner_sum_gather` reads the all-to-all
receive buffer directly; same arithmetic.)

**Expert-TP items for C1 (EP8 x ETP8; `moe_ep_decode(finish=False)` + `route_finish`; j84/j89/j102, wall clock,
reps 1/16/32 slopes):** per item **~37 us at I_l 512** (j102, with the cross-iteration up prefetch; 42 us without),
~53 us at I_l 1024 (T 1-8); call base ~100-130 us wall (~30-50 us on device); the kernel folds its two program planes,
so the TP group all-reduces ONE plane [RC+1, 8192] fp32 with RC = min(128, min(E_L, 8) * T) (C1, T 1: 9 rows =
288 KiB); `route_finish` after the sum: **21 us** (RC 4-8), 37 us (RC 128) (j89). Router 14-16 us.
**C1 MoE layer inside ONE compiled region (j106, `bench_moe_c1`, 3 local routes, no launch floors):**
`ep_tables_dev` + expert-TP kernel = **157 us**, + `route_finish` = **181 us** per layer (the engine should put
router -> ep_tables_dev -> moe_ep_decode(finish=False) -> coll.ar("moe_tp") -> route_finish in the same region:
then no per-kernel launch floors are paid; `coll` functional collectives work inside regions). **With the router
kernel in the region (j142, after the n_iter fix): 219.5 us per layer** (router -> tables -> ETP kernel ->
route_finish, E_L 32, I_l 512, 3 routes; no-router 183.8 us in the same job, so the router costs ~36 us in-region).
Where the router overhead goes (j145 / j149, single samples, +-15 us): with fixed routing the tables are hoisted out
of the layer chain; made input-dependent they cost ~30 us on the critical path (no_router_dep 203-207 vs no_router
171-185). **Tables as ONE NKI kernel** (`moe_tables_nki.ep_tables_kernel`, bit-exact to `ep_tables_dev` in the
simulator, device-verified j149 rel err 1.4e-5) and **fused into the router** (`ergo_router(..., local_rep=, RC=,
rmask=)` returns the 7 tables only): full layer 256.9 (torch tables) -> 242.2 (table kernel) -> **231.4 us (fused)**
in one job; the remaining ~35 us over no_router_dep is the router's own latency on the critical path (gate 4 MB
stream + logits + top-8), vs 15 us throughput. Padding rows (rmask 0) route nowhere (no work items).
**EP64 per-item attribution (j145 / j149, T 32, 4 items, lr layouts):** 142 us per item; without the weight DMAs
128 us (PE side), without most weight matmuls (dbg 2) 81 us (DMA side: 64 MiB / 81 us = 830 GB/s per LNC). The
item is PE-bound (128 vs ~122 us at 275 GB/s per physical core); the overlap loss is ~14 us; deeper rings do not
help (nr_up / nr_dn 6/6: 143.7, 4/8: 142.8, 8/4: 153.2). The remaining lever is FP8 activations (double-row PE
rate), not DMA.
**MoE status update (moe agent, 2026-12-06).** Decode defaults now: wide epilogue (with `wide_keep`, j319 / j324:
-34 us per C1 layer), TensorE column tiling `ERGO_MOE_CTILE=2` (nkilib mlp_tkg's trick; j334 / j336 / j350: -30 us per
C1 B1 layer, -49 / -54 at 4 / 8 verify rows, C1 B1 p50 40 -> 38 ms), `ERGO_MOE_SCRATCH_OUT=0`, the host `rmask_all`.
Opt-in (measured, not default): `ERGO_MOE_FP8_ACT` (-12 us / item, 3.8 % error), `ERGO_MOE_FP8_UP` (E4M3 x on the up
only, bf16 + ctile down), `ERGO_MOE_FUSED_EP` (-5 us), `ERGO_MOE_CTC` (column tiling by output chunk), dq / dpf (no gain).
EP8 x ETP8 (j310) and intra-chip EP16 x ETP4 (j336) lose to EP64 at C1 and at verify shapes. Real C1 routing is
random-like (j294: busiest rank 1.295 items). Prefill: `ERGO_MOE_PREFILL_DET=1` (batch-independent accumulation order,
j330 no cost, j333 gate). **nki2 prefill pieces at SP 4096 rows (j359, bf16, det; ms / layer):** DP gather 2.20,
router 0.52, tables 0.75, kernel 2.04, shared 0.38, [T, 2H] reduction 2.28, whole layer 7.41. The collectives are
bandwidth-bound (j366: +~1 ms per +512 rows per group; DP all-gather ~22 GB/s per rank across chips, world RS ~55 GB/s);
a rank map with each DP group on one chip loses on attention TP16 (sim verdict, keep today's map). Options being
measured: own-row router (`ERGO_MOE_PREFILL_LOCAL_ROUTER`, packed gather slower in j368), split gather
(`ERGO_MOE_PREFILL_SPLIT_GATHER`), no plane zeroing (`ERGO_MOE_PREFILL_NOZERO`).

**C1 B1 decode MoE pieces (moe agent, j282, 2026-12-04; synthetic, 64 ranks, T 4 gathered rows, per layer chained
8 x in one region minus the floor):** whole layer 552 us (two gathers, fp32 reduction); rows + rmask all-gathers 109
(one gather 76; the rmask gather is gone since 89373f4: `ops.rmask_all` / `block_body(rmask_all)` -> `rm_all`);
fused router + tables 33; EP kernel fixed cost 87 (0 items) + ~145 per item on the busiest rank (C1: 1 item 71 %,
2 items 29 % of steps); shared expert ~0; world reduction [T, 2H] 125 fp32 / 122 bf16 / [T, H] 108 (latency-bound:
bf16 buys 3 us, off); shared over attn_tp (SHARED_GROUP) adds an AR16 (+104), a loss at decode. Knobs:
`ERGO_MOE_DEC_GATH1` (rows + mask in one gather when no rm_all; default on), `ERGO_MOE_DEC_RED_BF16` (off),
`ERGO_MOE_FP8_ACT` (E4M3 activations + TensorE double_row in the EP decode kernel: the item is PE-bound, 128 of
142 us; relaxed numerics ~2-4 % per expert output; off until the tf / fr gates accept it).

**Decode MoE input: one world all-reduce (moe + engine2; proposal 2026-12-04, MoE side on main with the CPU proof
`test_decode_ax_all_matches_gathered`).** Today a decode MoE layer pays three collectives: the attention o-proj
all-reduce over attn_tp (~95 us at T 4), the MoE's all-gather of the group rows over attn_dp (76 us) and the MoE's
world all-reduce of [routed | shared] (125 us). Replace the first two by ONE world all-reduce:
- attention side (engine2, `attn_body` / `block_body`, decode rows, dp > 1): instead of `ar(o_partial, "attn_tp")`,
  build `ax` [dp * R, 2H] fp32, zeros except this group's rows g * R .. g * R + R - 1 = [o-proj partial | residual x
  on the group's attn_tp rank 0 only (others 0: exact)], and `ax_all = ar(ax, "world")` (= [a | x] of every group's
  rows, a reduced over attn_tp). The layer's attention output for non-MoE consumers is `own(ax_all)[:, :H]`.
- MoE side (moe, done): `moe_decode_kl_body(..., rm_all=, ax_all=, own=coll.own)` / `block_moe_kl(..., ax_all=,
  own=)`: residual + ffn_norm on all T rows (no gather), `own` (new `Coll.own`: this group's rows of a group-major
  tensor by the same `gsel` index input as `red`) picks the group's new residual; `x` / `a` unused.
- expected: ~95 + 76 -> ~125 us per MoE layer (~-50 us, ~-3 ms per C1 step); the all-reduce moves T x 2H fp32
  (256 KiB at C1) - latency-bound like the reduction. Decode MoE rows only (R <= 16); prefill keeps the gather.

**MoE speed status (moe agent, 2026-12-04; synthetic 64-rank layer benches j226 / j229 / j238, full model j236):**
- Engine options / knobs (all on the ONE kernel-layout expert copy; `ERGO_MOE_ONE_COPY=1` builds it on the host at
  load, recommended for every NKI MoE run): `moe_decode=nki` (EP decode kernel, router + work tables as one NKI
  call for Ergo's top-8, per layer and in decode blocks); `moe_prefill=nki2` (one region per MoE layer: NKI router
  over the gathered rows `ergo_router_rows`, device work tables, dense-combine prefill kernel `moe_ep_prefill(
  slot_w=, x_exact=)`, [routed | shared] in one reduction) - also inside `block_prefill` regions;
  `moe_kl.DENSE_PLANES_BF16` / `DENSE_RED_BF16` (env ERGO_MOE_PLANES_BF16 / ERGO_MOE_RED_BF16), read per call.
- Decode, per layer (chained in one region): C1 B1 (4 gathered rows) **0.48 ms** (torch MoE 1.07 at the same rows,
  ~2.3 with the old 16-row padding), C32 B8 (32 rows) 0.58 ms (torch 1.16). j224 4-layer preflight with
  moe_decode=nki: decode step 15 vs 21 ms.
- Prefill at SP (4096 gathered rows), per layer: nki2 8.5 ms fp32 / 7.0 ms bf16 planes + reduction (torch 32 ms;
  pieces j229: reduction 3.6 fp32 / 2.3 bf16, kernel + gather 3.5, shared expert 1.6, tables 0.9). Full model j236
  (1024 rows per group, ONE_COPY): torch 882 tok/s, nki2 bf16 per layer 1367, **nki2 + block_prefill 2 (bf16) 3413
  tok/s** (region calls 210 -> 32), block_prefill 4 2611. Hidden vs torch: 1.4 % (fp32 per layer) -> 5.8 % (bf16)
  -> 10.3 % (block 2, bf16); tokens equal - the fr / tf gates decide between bf16 and fp32 reduction.
**Prefill MoE decision (moe agent, 2026-12-03, j174 partial rows; C32 shapes: world 64, 4 experts per rank,
DP4 x TP16, 1024 gathered rows, spread routing; wall per region call incl. launch):** prefill kernel 0.88 ms;
option-A combine = all-to-all 2.15 / 2.79 / 5.25 ms at C 8 / 16 / 64 + owner sum 0.23 + all-gather + perm 1.67;
a world reduce-scatter of the dense [1024, 8192] partial 2.0 ms (bf16 or fp32 alike); option-A body 4.1 (C16) /
6.6 ms (C64; C64 is the skew-safe size at 256 rows per group).
- Fork (a) **one region per MoE layer, tables on device** (`moe.prefill_tables_dev`, no sort / scatter; static
  shapes per chunk size): yes - no host round trip, rank- and precompile-consistent, and it fits multi-layer prefill
  regions (`moe_prefill=nki1` / `nki2` in blocks via `block_moe_kl`; model.py gates `block_prefill`).
- Fork (b) **combine: dense reduce-scatter, not the all-to-all** (`moe_prefill=nki2`): the kernel adds every
  weighted route row into fp32 token planes (`moe_ep_prefill(slot_w=)`, DMA RMW scatter) and the routed partial rides
  the shared expert's world reduction ([routed | shared], as in decode). No capacity C, any routing skew, one fewer
  collective. Option A (nki / nki1) stays for comparison; nki2 is the intended default (to be confirmed on device:
  j181 microbench, scaffold's prefill_bench).
**One expert copy + NKI prefill MoE in the seed engine (moe agent, `engine/moe_kl.py`):** engine option
`moe_prefill` = "torch" (default) | "nki". "nki" builds the kernel layout once per MoE layer and drops the torch
expert copies (one HBM copy, the j156 OOM cause); prefill rows (R > 16) run the NKI option-A path (`_moe_nki`, with
the 5147984 capacity fix), decode rows the torch MoE body reading the kernel layout through `moe_layout`'s
bit-exact inverse views (per layer, and in decode block regions via `block_body(moe_fn=block_moe_kl)`); `moe_impl`
stays "torch". Prefill steps must stay per-layer under it (model.py gates `block_prefill` on `moe_prefill ==
"torch"`; `block()` raises otherwise). CPU proof: `test_moe_kl_cpu.py` (4 gloo ranks, kernels in the NKI simulator,
H 2048): same tokens as the torch run, hidden within 2e-2, block 1 and 2.
**C1 MoE in the engine (moe agent, `engine/moe_etp.py`, preset `v1lite-c1`: v1-lite attention + MoE EP8 x ETP8 on
the chip-stride cells, `shards-v1-c1` expert slices remapped from the shard dir's linear (ep, tp) numbering, j152):**
torch expert-TP reference (`ffn_moe_etp_body`: slices -> moe_tp all-reduce of the un-normalised outputs -> norm ->
weights) gives the same 36 tokens as v1lite-c32 (EP64) on the 4-layer real prefix; the NKI decode region
(`moe_etp_decode_body`: router + fused tables -> `moe_ep_decode(finish=False)` -> moe_tp all-reduce -> route_finish
-> [routed / moe_tp | shared] world reduction) teacher-forced vs it: 35/36 tokens, max hidden rel err 2.5e-3.
`moe_impl` nki / nki_decode use it for decode rows (R <= 16); prefill stays on the torch ETP path. Block regions:
`block_body(moe_fn=moe_etp.block_moe)` (j155: block 4 torch 36/36 exact, block 4 + nki_decode 35/36, 2.5e-3).
j155 also checks the j147 fix (owner rows padded to ceil(R / tp)): v1lite-c32 `moe_impl nki` (option-A prefill at
R 188 / tp 16 + NKI decode) runs, 36/36 tokens teacher-forced, max hidden rel err 2.5e-3.
**EP64 decode with long-run DMA layouts (j105):** **142-149 us per active expert** (was 151-157; `moe_layout.
kernel_args(..., qblocked=True)` + `up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4`, used by
`moe_device` for whole experts). Splitting the up into column groups (`usplit`) did not help (j103/j105).
**C1 MoE layer estimate (busiest core, 2 local routes):** router 15 + ETP call ~40 + 2 x 37 + route_finish 21
~= **150 us + the 8-rank all-reduce of 288 KiB** (sim target 100-120 us).
Tried and rejected (device-measured, kept behind flags, off): weights-stationary T=1 path `ws1` (j99: 84-91 us per
item, j100 with prefetch 65-78 us, although perf-sim predicted 20-26 us), down-slice prefetch `dn_early`, whole-slice
loads. EP64 decode with the up-block prefetch (j101): 149-161 us per active expert (no change vs j89).

**Routed experts, decode (v2 kernel `expert_ffn`, pre-transposed x, G = 4-8 items per loop iteration; j14/j17)** —
per-item cost at small I_l is fixed overhead (instruction / DMA latency chains), not bandwidth; being worked on:

| I_l (layout) | bytes / item | t_item (us) | t_call (us) | GB/s per core |
|---|---|---|---|---|
| 4096 (EP, whole expert) | 64 MiB | 143 | 16 | 469 |
| 2048 (expert-TP2) | 32 MiB | 80-84 | 20 | 400 |
| 1024 (expert-TP4) | 16 MiB | 51 | 18 | 330 |
| 512 (expert-TP8) | 8 MiB | 28.5 | 13 | 294 |
| 256 (expert-TP16) | 4 MiB | 21.3 | 18 | 197 |
| 64 (expert-TP64) | 1 MiB | 18.4 | 20 | 57 |

**Prefill tiles (Tb = 128 rows per item, v2, pre-transposed x, G = 2; j17)**: I_l 4096: 158 us per 128-row item
(108 TFLOPS per core, 69 % of the BF16 peak); I_l 1024: 60 us. A prefill call with R_e routed rows of local expert e
costs about `t_call + sum_e ceil(R_e / 128) * t_item128` (weights re-stream per 128-row item; HBM is not the limit).

**Shared expert / dense layer 0 (same kernel, BF16 weights, one item = all T <= 32 tokens; j17)**, one call:
I_l 128 (shared TP64, 4 MiB): 48 us; I_l 512 (shared TP16 or dense TP64, 16 MiB): 69 us; I_l 2048 (shared TP4 or
dense TP16, 64 MiB): 166 us. (Output = fp32 partial over the shard; the TP group sums it, then the shared RMSNorm.)

**Hardware ceilings measured on one core (j14 `probe_hw`)**: TensorE ingests FP8 weights at ~275 GB/s per physical
core (~550 GB/s per LNC2 core) in either orientation (weights moving: 237 ns per [128 x 512] tile; weights
stationary: 60 ns per [128 x 128] tile with <= 32 moving columns); DMA HBM->SBUF reaches ~650 GB/s per LNC2 core with
8 KiB contiguous runs (~490-530 with 2 KiB runs). So the whole-expert decode item is TensorE-bound (floor ~122 us
per 64 MiB); faster needs FP8 activations, not more DMA: TensorE double_row (FP8 x stationary, FP8 weights
moving [128, 2, 512]) streams 2x the weight bytes per instruction (j17: 236 ns per 128 KiB), but quantizing the
activations to E4M3 costs ~2.4 % relative error per expert output (vs 0.1 % for BF16) on a real expert: an operator /
numerics decision, not enabled.
Four cores of one chip running the kernel at once: same per-core time as alone (j7: no HBM contention at this rate).

**Router / combine (j23, NRT device time, one region each)**: nkilib router 83-100 us (fp32 weights, T 1-128), torch
router 52-91 us, torch combine 72 us (8 routes) .. 1.96 ms (1024 routes) - far too slow; replaced by `ergo_router` and
the fused EP kernel (being measured). **Timing method from 2026-12-02 late**: wall clock only (operator rule: no NRT
profiles); rows say `pipelined_ms` (back-to-back, 8 in flight) instead of NRT device time.

**Layout implications** (for the simulator's ranking): (1) EP (whole experts, E_L = 4 per core) pays ~145 us per
active local expert, so the busiest core bounds a decode layer (C32: some core usually has all 4 experts active, ~600
us; C1: 1-2 active, 160-300 us). (2) Expert-TP shards balance the load but (a) pay t_item's fixed part per item
(being reduced) and (b) need the per-route fp32 partial y [routes, 8192] summed across the TP group **before** the
expert RMSNorm (~32 KiB per route), which is large at C32 (256 routes = 8 MiB per layer).

## Attention kernel API
_Owner: attn agent. Status: draft (2026-12-02); layouts below are what the kernels are being built against — tell
attn before you depend on a detail marked (tbc)._

**File ownership (agreed 2026-12-03, attn / scaffold / moe; change by agreement).** attn: `ergo/neuron/ops/attn_*.py`,
`ergo/neuron/ops/kv_pages.py`, `ergo/neuron/bench/{bench_attn*, bench_fused_coll, bench_coll_interleave,
probe_attn_dma, attn_table}.py`, `ergo/neuron/tests/test_attn_*.py`, `docs/perf/attention.md`, this section.
scaffold: `ergo/neuron/engine/**` (incl. `cp_attn.py`: attn proposes patches, scaffold applies), `ergo/service/**`,
`ergo/neuron/runtime.py`, `scripts/` (incl. the prefill path: `model.py` block / block_prefill dispatch, sequence-parallel
prefill in `scheduler.py` + `neuron_ops.attn_body` / `begin`, `prefill_bench.py`). moe agent: `ergo/neuron/ops/moe*.py`,
`ergo/neuron/engine/moe_kl.py` + `moe_etp.py` (engine-side MoE paths; the `moe_prefill` / `moe_impl` branches of
`neuron_ops.set_option` and `_layer`), `ergo/neuron/bench/bench_moe*`, `ergo/neuron/tests/test_moe*`.

**Model facts (from transformers `modeling_ergo` / `configuration_ergo`, checkpoint names verified in
`/scratch/models/ergo/meta/headers.json`).**
- Global layers: `(layer_idx + 1) % 4 == 0` -> layers 3, 7, ..., 63 (16 layers). They use **no RoPE (NoPE)** and attend
  the full causal context. `global_attention_scale` is null -> no extra QK scale.
- Local layers: the other 48; sliding window 512 **including the current token** (key j visible to query i iff
  `0 <= i - j <= 511`); RoPE theta 1e6 over the full head_dim, **interleaved pairs** (2i, 2i+1) (`rotate_half` takes
  `x[..., ::2]`, `x[..., 1::2]`), angles in float64 in the reference.
- Both: `attention.wqkv.weight` [10240, 8192] BF16 = rows Q (64 heads x 128) | K (8 x 128) | V (8 x 128), no bias;
  per-head QK RMSNorm (`q_norm`, `k_norm`, fp32 weight [128], eps 1e-12) **before** RoPE; softmax scale 1/sqrt(128);
  `attention.wo.weight` [8192, 8192] (out, in). Input norm `attention_norm` and the post-attention norm / residual
  gates stay outside the attention kernels (the engine owns them); the attention kernels take the normed BF16 input.

**Weight pre-transform (load time, exact).** Within every Q and K head the 128 rows (and `q_norm`/`k_norm`) are
permuted to `perm = [0, 2, 4, ..., 126, 1, 3, ..., 127]`, so interleaved RoPE becomes the contiguous-halves form
(`rope_contiguous_layout=True` in nkilib). Q.K is invariant (both permuted), V/wo unchanged. The same permutation is
applied on global layers (no RoPE; keeps one code path). **The K cache therefore holds K in the permuted basis**; only
the attention kernels ever read it.

**Per-rank sharding (attention TP = t in {8, 16, 32, 64}).** Rank r owns Q heads `[r*64/t, (r+1)*64/t)` and the KV
head `g = r // (t/8)` (t > 8: the KV head is replicated on t/8 ranks, or the t/8 ranks split it by context (CP) /
batch (KVDP), see below). Kernel weight layouts per rank: `W_qkv` [8192, (tq + 2) * 128] (= rows of wqkv for the
rank's Q heads, then K_g, then V_g, transposed, permuted as above), `W_out` [tq * 128, 8192] (= `wo[:, cols].T`); the
output projection result is a partial sum -> all-reduce (or reduce-scatter) over the attention TP group, owned by
the engine. DP-attention = several independent TP8 groups (same per-rank kernels, smaller batch).

**KV cache (BF16).** Page = **128 tokens** of one layer and one KV head. Per rank and per layer:
`K_pool[l]`, `V_pool[l]`: `[num_pages, 128, 128]` bf16 (page, token-in-page, head_dim), K not transposed. One page
(K or V) = 32 KiB; one token of one layer (K+V, one KV head) = 512 B. Pools must be **zero-initialised** (masked slots
still enter P.V; NaN garbage would poison it).
- Global layers: per sequence a positional page table `pages[b, j]` = page holding positions `[128 j, 128 j + 128)`;
  entries past the sequence are -1 (skipped by the kernel's DMA). Slot of position p = `pages[b, p // 128] * 128 +
  p % 128`. Pages are shareable across sequences (prefix cache) and copyable to the host tier page by page (32 KiB
  per page per K/V per layer per KV head; a token-page of all 16 global layers on one rank = 1 MiB).
- Local layers: per sequence a **ring of R = 5 pages** (640 slots >= window 512 + one page), the same page ids in
  every local layer's pool. Page index j (positions [128 j, 128 j + 128)) lives in ring entry `j % 5`. Decode step
  at position p reads the 5 ring pages in positional order starting at page `k0 = max(0, (p - 511) // 128)`, so the
  kernel sees a positional window of 640 slots whose slot i holds position `128 k0 + i` (mask: start = p - 511,
  end = p). Prefill of a chunk [s, e): prior = ring pages of page indices `a/128 - 4 .. a/128 - 1` (a = 128 floor(s /
  128)), active = the ring page of index a/128 (already holds a..s-1) plus fresh pages for the rest of the chunk;
  after the chunk the ring is re-pointed to the active pages of the last 5 page indices (no copy; dropped pages
  return to the local pool). The host manager owns this bookkeeping; kernels only see page tables.
- Context parallel (CP = c ranks per KV head, for t > 8 or long contexts): global page j of a sequence lives on rank
  `j % c` of the group (round-robin page interleave, nkilib's `cp_interleave_size = 128` / `kvp_group_size = c`);
  each rank's page table lists only its own pages. Decode merges the per-rank partial outputs with their softmax
  max/sum (LSE merge) inside the kernel's CP collective. Local layers are never context-split (replicated or batch
  split).

**Kernels (`ergo/neuron/ops/attn_*.py`, on nkilib 2.33; simulator tests `ergo/neuron/tests/test_attn_nki.py`, device
check j9: all match the CPU reference, rel err <= 0.4 %, KV writes exact and in place).** Shapes per rank; tq = Q
heads per rank, B = batch, T = chunk tokens. Kernel functions are plain (caller: `wrap_nki(nki.jit(f))[2](**args)`
inside the layer's compiled region); `*_args` helpers build the arguments from Ergo-level inputs.
- Decode, one layer: `attn_decode.decode_kernel_local` / `decode_kernel_global`, args from
  `attn_decode.decode_args(x [B, 8192] bf16 (normed), RankWeights, K_pool, V_pool, table, pos [B], local, s_ctx)`
  (table: global = positional pages [B, n]; local = ring [B, 5]) -> `(out [B, 8192] bf16 o-proj partial, K_pool,
  V_pool)`; the new token's K/V is written in place. nkilib `attention_block_tkg` (QKV + QK-norm + RoPE + paged
  flash-decoding + KV append + o-proj in one kernel). Global: S_ctx = context bucket, a power-of-two multiple of
  16384 (the kernel folds 128 blocks per tile). Local: the ring is presented as a positional window of 1024 slots
  (`LOCAL_S_CTX`, 8 page entries, the last 3 always -1).
- Prefill, one layer, one sequence chunk: `attn_prefill.prefill_qkv` (torch) -> `prefill_args(q, k, v, table, s,
  local)` -> `kv_write_kernel(k, v, K_pool, V_pool, slots)` (NKI scatter, in place) -> `prefill_attn_kernel(q,
  K_pool.view(P,1,128,128), V_pool..., block_tables, prior_tokens, tq, local)` (nkilib `attention_segmented_cte`) ->
  `o_proj` (torch). Chunk queries start at the page boundary a <= s (lead padding rows), length rounded to 128.
- Context-parallel decode (global layers): `attn_cp.decode_partial_kernel(qT [128, B*8] (normed, roped, scaled),
  v_zero, K_pool, V_pool, local_pages, pos_ids = n_local(pos, rank, c), active_mask = 0)` -> (o_unnormalised
  [B, 8, 128, 1], m [B*8, 1], l [B*8, 1]); the owner rank writes the new token's K/V first (kv_write / slots, -1 on
  the others); `attn_cp.merge([(o, m, l) per rank])` -> exact output. Helpers `n_local`, `local_table`. Device-checked
  (j15). The Q all-gather / partial exchange collectives are the engine's.
- **Engine contract: one attention kernel launch per layer for decode.**
  - local layers (48): `attn_decode.decode_kernel_local` (nkilib attention_block_tkg: QKV + QK-norm + RoPE + ring
    attention + KV append + o-proj), args `decode_args(..., local=True)`.
  - global layers (16): `attn_decode_mega.global_decode_mega_kernel(x, W_qkv, qn_b, kn_b, W_out, K, V, pagesT, lens,
    slots)` (QKV + QK-norm + KV append + paged long-context attention + in-kernel merge of the 2 programs + o-proj),
    args `attn_decode_mega.mega_args(x, W, K, V, table, pos, n_pages)` (n_pages multiple of 128). Returns
    (out [B, 8192] bf16 partial, K, V). For CP > 1 the merge across CP ranks is still the engine's (use
    `decode_gather_kernel` + `attn_cp.merge` there). Device-checked (j107/j109); 7-19 % faster than the composed v2 region
    at B >= 16, slower at B <= 2 (use v2 / the fused block there): docs/perf/attention.md.
  - Both return the o-proj partial; the TP all-reduce / reduce-scatter follows (rank maps: "Rank maps for collectives").
- Long-context global decode (preferred over the fused block at >= 64k tokens per rank; the fused block stays the
  fallback): `attn_decode_long.decode_gather_kernel(qT, K_pool, V_pool, pagesT, lens)` with args from
  `gather_args(q, K_pool, V_pool, table, lens, n_pages)` (n_pages a multiple of 128; same page layout, -1 past the
  length) -> per-program partials (o, m, l), merged with `attn_cp.merge` (also across CP ranks: pass the rank's local
  table and its `n_local` as lens). Composed layer: `global_decode_layer(kernels, x, W_qkv, q_norm, k_norm, W_out, K,
  V, pagesT, lens, slots)`. Device-checked (j34/j36/j39); ~555 GB/s of KV at large contexts (docs/perf/attention.md).
- Local (sliding-window) decode attention core (engine option `local_attn=nki`; simulator + CPU engine tokens equal to
  the torch path): `attn_local.local_decode_attn(q, Kp, Vp, slots_r, kpos, qpos, scale) -> o [B, tq, D]` fp32 (kernel
  `local_decode_attn_kernel(qT [D, B*tq] fp32 scaled, K / V [n_slots, kvh*D] bf16, slots [B, S] int32, kpos [B, S]
  fp32, qpos [128, B] fp32)`). Replaces attn_body's window gather + masked softmax + P.V for local launches with Tq 1
  on the engine's own pools / indices (S a multiple of 128: KEY_BLOCK 512; padding kpos 2^30 / qpos -1 -> o = 0).
  Static (no runtime loops), fp32 math on the bf16 K / V like the torch path; QKV / norms / RoPE / KV write / o-proj
  stay torch, so prefill and the cache are unchanged. Needs bf16 local pools (device default).
  Device (j256): not faster than the torch core inside a region (0.053 vs 0.036 ms at C1), so keep the default
  "torch". `local_attn=skip` is bench only: it drops local decode layers, to bound their share.
- **`local_attn=fused`** (attn, 2026-12-04): the whole local decode attention (QKV, Q / K RMSNorm, interleaved RoPE,
  the new token's K / V write into its slot, windowed paged attention, o-proj) as ONE nkilib `attention_block_tkg`
  call per local layer (`attn_local.fused_local_decode` / `fused_local_kernel`).
  - Needs 1 KV head per rank and head_dim 128 (v1 layouts).
  - Setting the option stores the local layers' `wqkv` transposed ([H, (tq+2)*D], the kernel's layout; toggled back
    when unset). attn_body's local prefill then reads `h @ wqkv`. Global layers are untouched.
  - Simulator / CPU engine: within 0.4-0.6 % of attn_body's math per call (bf16 inside the block).
  - Device validation through engine2's loads (decode_bench A/B + gates).
- Per-row runtime fold count (fix 3; device-checked j194): `attn_decode_long.decode_gather_dyn_kernel(qT, K, V,
  pagesR, lens, trips=None, Ks=None, Vs=None, TOK=64, q_scale=1.0, row_dge="hw", stage="full", reg_per_row=False,
  U=1)` with args from `gather_args_dyn(q, K_pool, V_pool, table, lens, n_pages, host_trips=False, Ks=None,
  Vs=None)`: pagesR `[B * nf2, 128]` int32 (row b * nf2 + f = fold f's page ids; nf2 = n_pages / 128 rounded up to
  even, -1 padded), lens `[128, B]` fp32; outputs and merge as `decode_gather_kernel`. Each row runs only its own
  folds (a `fori_loop` whose trip count is computed on chip from lens: no engine-side count, so the [1,1] -> [1,128]
  rule does not apply). Pick per batch with `prefer_dyn(lens, n_pages)` (device-fitted cost model
  `decode_gather_cost_ms`): dyn for mixed lengths / padded rows / long C1 rows, static for uniform or short rows.
  `stage`, `reg_per_row`, `U` are bisect / tuning knobs (keep defaults).
  - **The kernel choice must be the same on every rank of a region** (pick from data every rank sees). Per-rank
    picks hung the CP decode at position 128 (j202 / j204), while both kernels alone pass those shapes (j205).
    `prefer_dyn` returns False until the rank-uniform pick has an in-region device check (`ERGO_DECODE_DYN=1`
    enables it).
  - NKI rule learned (j192): a `fori_loop`'s per-iteration barrier spans the LNC2 program pair, so both programs
    must run the same trip count; unequal counts hang the device (NRT timeout, status 5).
- CP prefill (global layers, chunk of a sequence whose pages are round robin over c ranks; simulator-tested, device
  check pending): `attn_prefill_cp.prefill_cp_partial_kernel(q [8, Tq, 128] (unscaled; row 0 at page-aligned a),
  K/V pools as [P, 1, 128, 128], local_table, prior_tokens, q_offset, rank, c)` with args from `rank_args(table, a,
  Tq, rank, c)` -> (out, neg_max, sum_recip) per rank; `attn_prefill_cp.merge(parts)`. The chunk's K/V must be
  written to its owner ranks' pages first. The engine all-gathers the chunk's Q over the CP group and exchanges the
  partials (collectives probe `bench_attn_coll.py`, pending devices).
- CP prefill **v2 (preferred, j97: 1.6-1.9x faster than the KV-parallel v1)**: per rank `kv_pages.page_gather_kernel`
  of its pages (`flat_rank_args(table, a, Tq, tq, rank, c)` -> pages, bounds, L) into K / V [1, L, 128], then
  `attn_prefill_cp.prefill_cp_flat_kernel(q * 1/sqrt(128), k, v, bound_min, bound_max)` -> (o_unnormalised, neg_max,
  sum); merge with `merge_flat(parts, Tq)`. Device-checked (0.28 % / 0.33 %).
- Composed global decode v3 (projections in nkilib's block, attention in decode_gather):
  `attn_decode_long.global_decode_layer_v3`, simulator-tested.
- KV pages for the host tier / prefix moves: `kv_pages.page_gather_kernel(pool, ids [n, 1]) -> [n, 128, 128]`,
  `page_scatter_kernel(pool, ids, data)` (in place; ids < 0 skipped). Device-measured with the host copies (j91): whole
  node 24 GB/s HBM -> host, 98 GB/s host -> HBM (unpinned; docs/perf/attention.md "Host KV tier bandwidth").
- Reference: `attn_ref` (`decode_step`, `prefill_chunk`, `shard_weights`, `full_attention_hf`).
- Measured times (per rank, one layer; fitted model + tables for the simulator): **docs/perf/attention.md**, rows in
  `ergo/neuron/bench/data/attn_j*.json[l]`. Global decode ~370 GB/s of KV per core, unchanged with 4 cores per chip
  busy; prefill attention ~62-66 TF/s per core.
- NKI trace cache: kernels are cached by the *wrapper's* source and arguments, not by nkilib's; after changing the
  nki-library (or anything a wrapper calls) run with `NKI_ENABLE_TRACE_CACHE=0` once.
- Not yet: multi-sequence prefill batches, the local ring id-swap helper for the KV manager (the bookkeeping is
  specified above), CP prefill (nkilib `attention_kv_parallel_segmented_cte`).


### Rank maps for collectives (attn agent; measured j75 / j81 / j85, 64 ranks, one process per core)
Core c = 4 * chip + slot (16 chips x 4 LNC2 cores), rank = core. Groups made with `dist.new_group` per cell + the lite
runtime mesh registry (`register_mesh`), collectives traced into the region (`_functional_collectives`).
**A group whose ranks are spaced by 8 (e.g. {i, i+8, ..., i+56}) does not run: every NEFF with a collective on it fails
at schedule ("Failed to schedule neff execution ... Invalid").** Maps that load and run (probe:
`ergo/neuron/bench/bench_attn_coll.py`, rows `ergo/neuron/bench/data/j8*_attn_coll.jsonl`):

| layout | group A (cells) | group B (complement) | notes |
|---|---|---|---|
| TP8 x CP8 | TP8 = `{4 (8h + i) + s : i < 8}` (one core per chip on chips 8h..8h+7; stride 4) | CP8 = `{4j + s, 32 + 4j + s : s < 4}` (all cores of chips j and j+8) | the only TP8 x CP8 pair found; TP8 on consecutive cores has a stride-8 complement |
| TP16 x CP4 (preferred) | TP16 = 16 consecutive cores (4 chips) | CP4 = `{i, i+16, i+32, i+48}` (stride 16) | both fast |
| TP16 x CP4 (alt.) | TP16 = `{4 ch + s : ch < 16}` (one core per chip) | CP4 = the 4 cores of a chip | TP16 collectives 2-5x slower |
| EP8 x ETP8 (C1 MoE) | as TP8 x CP8: one partition stride 4 over 8 chips, the other the chip pair (j, j+8) | | put the per-layer heavier collective on the chip-pair cells |
| TP8 alone / DP | 8 consecutive cores | (stride-8 complement unusable) | |
| world | all 64 | | |

Per-collective device cost (slope of 65 chained ops in one region, synced wall clock; us; bytes = per-rank input):

| group | all_reduce 64 KB | all_reduce 512 KB | all_gather 16 KB / 64 KB / 1 MB / 4 MB | all_to_all 64-128 KB / 4-8 MB | reduce_scatter 128 KB / 1 MB |
|---|---|---|---|---|---|
| tp8 (consecutive) | 23.5 | 35.3 | - / 16.8 / - / 239 | 11.7 / 201 (8 MB) | 26.4 / 36.3 |
| tp8_s4 (stride 4, 8 chips) | 65.1 | 75.5 | - / 45.9 / - / 631 | 26.9 / 333 (8 MB) | 50.0 / 65.7 |
| cp8_mix (chip pair) | 23.3 | 43.9 | - / 13.7 / n.s. / n.s. | 11.9 / 124 (8 MB) | 26.1 / 39.9 |
| tp16_c (4 chips) | 25.4 | - | 16.4 / - / 127 / - | 18.3 / 155 (4 MB) | 28.7 (256 KB) |
| cp4_s16 | 40.8 | - | 29.2 / - / 94.7 / - | 20.5 / 156 (4 MB) | 38.4 (256 KB) |
| tp16_s4 | 121 | - | 72.7 / - / 243 / - | 37.8 / 198 (4 MB) | 78.1 (256 KB) |
| cp4_chip | 16.1 | - | 7.9 / - / 31.0 / - | 8.9 / 42.9 (4 MB) | 18.8 (256 KB) |
| world (64) | - | - | - / 49.0 / - / - | 37.2 (64 KB), 40.4 (512 KB), 195 (4 MB), 762 (16 MB) | - |

n.s. = not supported: cp8_mix all_gather with a 32 MB result is refused by the runtime ("currently not supported");
8 MB aborted the process. Noise: about +-10 us at these sizes. Groups spread one core per chip over many chips are
2-5x slower than groups on 1-4 neighbouring chips, so the TP8 x CP8 map pays ~65 us per TP8 all-reduce (vs ~24 us
consecutive). With 64 layers that is ~2.6 ms per decode step; TP16 x CP4 on the preferred map avoids it.

## Engine / layout config
_Owner: scaffold. Status: draft (2026-12-02). Code: `ergo/neuron/engine/{layout,batch,model,runner}.py`; test
`ergo/neuron/tests/test_engine_ref.py`._

**Layout** (`ergo.neuron.engine.layout.LayoutConfig`, pure Python, JSON-serializable; the simulator picks the values):

| field | meaning | constraint |
|---|---|---|
| `replicas` | independent engines (own scheduler + KV) on cores `[r*W, (r+1)*W)`, `W = cores / replicas` | divides 64 |
| `attn_tp`, `attn_cp`, `attn_dp` | attention: heads TP (KV heads replicated when > 8), context parallel, DP groups (each owns its requests' KV) | product = W |
| `moe_ep`, `moe_tp` | MoE: experts per rank = 256 / ep, expert intermediate 4096 / tp | product = W |
| `dense_tp`, `lm_tp` | layer-0 MLP + shared expert TP; vocab-sharded LM head | divide W |

Rank r of replica R runs on core `R * W + r` (`core(replica, rank)`); attention coords `(dp, cp, tp)` with tp innermost
(`attn_coords`), MoE coords `(ep, tp)` (`moe_coords`); collective groups by name: `groups("attn_tp" | "attn_cp" |
"attn_dp" | "moe_tp" | "moe_ep" | "dense_tp" | "lm_tp" | "world")` (replica-local rank lists). Presets in `PRESETS`
are **placeholders** (valid shapes, not decisions): `tp8dp8-ep64`, `tp8dp4-ep32x2`, `tp16-ep16tp4`,
`cp4tp8dp2-ep64`, `stub4` (CPU). The sim agent adds the chosen ones (or a JSON file; `layout.get(name_or_path)`).

**Step contract** (`batch.py`; the service never imports torch): the scheduler gives the runner a `StepBatch(step,
kind, seqs, ops)`; `seqs` = one `SeqRows(rid, group, start, tokens, gpages, lbase, lpages, sample)` per sequence (all
DP groups, lockstep); rows are positions `[start, start + n)`; `gpages` = positional global page table covering
`[0, end)`; `lpages` = local pages of page indices `lbase .. (end-1)//128` with `lbase = max(0, start-511)//128`
(matches the attention section's ring: after the step the scheduler keeps the last 5 page indices); `ops[group]` =
KV ops to apply before the step: `("spill", "g"|"l", page, host_id)`, `("fill", "g"|"l", host_id, page)`,
`("hfree", host_id)`. Runner returns `{rid: greedy token}` for `sample` rows. `ModelRunner` = `kv_capacity()`,
`warmup(progress)`, `step(batch)`, `close()`.

**Layer loop** (`model.ErgoEngine.forward`): run the batch's KV ops on this rank's pools, embed, then per layer i:
`h = ops.attn_norm(i, x)`; `a = coll.all_reduce(ops.attention(i, "global"|"local", h, step), "attn_tp")`;
`x = ops.attn_residual(i, a, x)` (post-attention norm + residual gate); `h = ops.ffn_norm(i, x)`;
`f = ops.moe(i, h, step)` (MoE layers; the op owns its dispatch/combine collectives) or `ops.dense(i, h)`;
`x = ops.ffn_residual(i, f, x)`; finally `ops.head(x[sampled rows])` -> token ids. `step.seqs / step.spans /
step.pools` give each sequence's rows and its DP group's `KVPools` (per global layer K/V `[global_pages, 128,
kv_heads, 128]`, per local layer `[local_pages, 128, kv_heads, 128]`, zero-initialised; `write`/`read` show the exact
addressing). Kernel agents implement an ops object with these methods (`attention` = decode/prefill kernels by
`step.batch.kind` and row counts; `moe` = router + expert FFN + shared expert) and a `Collectives` for their groups.
`RefOps` (CPU fp32, the reference agent's math) is the baseline: engine + scheduler (chunked prefill, 2 DP groups,
prefix reuse with shared window pages, host-tier spill/fill) reproduce `ErgoReference.generate` token-exactly on a
tiny synthetic checkpoint with window 512 / page 128.

**Neuron runner** (`runner.NeuronRunner`): the replica worker is rank 0, spawns `W - 1` peer rank processes (one per
core, `NEURON_RT_VISIBLE_CORES=<core>`, one `NEURON_RT_ROOT_COMM_ID` per replica), joins a gloo group, broadcasts each
StepBatch (`dist.broadcast_object_list`), every rank runs `ErgoEngine.forward` with its own ops
(`build_rank_engine`). Collective groups: `neuron_ops.make_coll(layout, rank)` builds one process group per partition
of `layout.groups(name)` for `attn_tp`, `attn_dp`, `global_cp`, `dense_tp`, `lm_tp`, `moe_ep`, `world`, registered
with the lite runtime's mesh registry (`register_mesh`, required for non-world groups inside compiled graphs);
identical partitions share one group (layout v0: `global_cp` = `attn_dp`). Region bodies call `coll.ar(t, name)` /
`coll.ag(t, name)` (functional collectives, lowered in-graph). Weights: `$ERGO_WEIGHTS=synth:<layers>:<seed>` for now.

**Layout v0 (sim, C32)** = preset `v0-c32`: `attn_tp 8 x attn_dp 8` (local layers), `global_cp_over_dp` (global layers
CP8 over the DP groups: group `global_cp` = ranks {t, t+8, ..., t+56}), `moe_ep 64` with `moe_dispatch="all_gather"`,
`dense_tp 64`, `lm_tp 64`, `embed_on_host`. Collective plan per layer: o-proj `all_reduce("attn_tp")`; global decode
Q `all_gather("global_cp")` + (o, m, l) exchange on `global_cp`; MoE dispatch `all_gather(rows, "attn_dp")`, combine
`reduce_scatter(partials, "world")` then `all_gather(rows/8, "attn_tp")` (shared expert / dense layer 0 partials
summed in the same reduce-scatter).

**Engine code ownership (2026-12-03; small merges, rebase often).**
- scaffold: `model.py` (ErgoEngine), `neuron_ops.py` structure (Coll, `plan_rows` / `begin` launch planning, block
  regions, ffn / embed / head bodies, throttling), `runner.py`, `bringup.py`, `batch.py`, `ergo/service/**`,
  `tools/agentx_device_smoke.py`.
- engine2 (CP4 + KV split for global layers): new module `ergo/neuron/engine/cp_attn.py` (global-layer attention
  bodies for CP / KV split, page ownership, LSE merge); may edit `neuron_ops.attn_body`'s global branch,
  `NeuronOps.begin`'s global-kind index building (a hook is fine), `layout.py` (CP / kv_split fields, new presets),
  `ergo/service/kvcache.py` + `scheduler.py` for the owner-striped global pool shared by the DP groups (keep
  `KVGroup`'s API; add, don't rename), `weights.py` / `warmup.py` (its own). Tell scaffold before changing
  `plan_rows` / `begin` signatures or `Step`.
  KV split across the TP16 pair (2026-12-03, in progress): engine2 owns `cp_attn.py` (pair + CP collectives, stripe
  ownership), the global-pool striping in `kvcache.py` / `scheduler.py` (stripes = attn_dp x 2, stripe -> DP group
  routing of KV ops), the `kv_split` group in `neuron_ops.make_coll`, the stripe filter in `NeuronOps.run_ops`, the
  CP hooks in `NeuronOps.__init__` / `begin` / `layer`, and a new preset `v1cps-c32` in `layout.py`; it does not change
  the C32 / C1 profiles before a device check (scaffold's batched load).
  Whole-step decode region for C1 (2026-12-03, in progress): engine2 adds the engine option `cp_fixed_pages`
  (`NeuronOps.OPTIONS` / `set_option`: fixed-shape CP decode indices, so a 64-layer region has one graph per batch
  bucket) and the CP index change in `cp_attn.py`; `block=64` itself is scaffold's existing block path (no change to
  `model.py`). Tests in `test_neuron_ops_dp_cpu.py`; profile changes (C1 `engine_options`) stay with scaffold after
  the device check.
  Local decode attention in NKI (2026-12-04, lead; engine2 agreed): attn owns `ergo/neuron/ops/attn_local.py`, the
  engine option `local_attn` ("torch" default | "nki": `NeuronOps.OPTIONS` / `set_option` branch, the `local_attn`
  element of `shape_key`'s decode tuple) and the `local_impl` branch in `neuron_ops.attn_body` (+ its kwarg through
  `block_body` / `_layer` / `block`). engine2 keeps everything else there (begin / _cp_index / shipping options).
  `local_attn=fused` (attn, bf9a813; engine2 acknowledged 2026-12-04): attn also owns the `fused` branch of
  attn_body (local Tq == 1), the `set_option("local_attn", "fused")` in-place `wqkv` transpose of the local layers
  (+ the local prefill `h @ wqkv` read while it is set) and its kvh == 1 / head_dim 128 check. The fused path writes
  the new token's K / V inside the kernel (aliased pool outputs), so engine2's debug options attn_cur_kv /
  attn_kv_dep / place_gather do not apply to it. Device A/B + C1 fr gate: engine2's C1 load j306.
  Global-layer projections (2026-12-05, lead; engine2 agreed): in `cp_attn.cp_decode_body` attn owns only the two
  ends, `_qkv` (input RMSNorm, QKV, Q / K RMSNorm) and the o-proj `part = att @ wo_T`, to be fused in NKI
  (ops/attn_global.py, engine option `global_proj`). engine2 owns everything between (global_cp all-gathers, KV
  write, decode_partial, scatter, exchange, merge, attn_tp all-reduce / place) and the hook lines in cp_attn /
  neuron_ops (`cp_stub` / `global_proj` kwargs through `_cp_attn` -> `cp_decode_body`). Bench-only `cp_stub`
  ("proj": zero q / k / v and o-proj partial; "all": no global decode attention) bounds the share first.
  Per-step index transfers (2026-12-04, lead; scaffold agreed): engine2 owns `NeuronOps.begin` / `build` /
  `_cp_index` / `_sp_slots`, the device shipping of their index tensors (`_ship`: reuse a device tensor whose host
  contents did not change; `_dev_launches`, the `rmask` property) and the packed block inputs (`_packed`, option
  `pack_idx`, `block_body(..., pk=)`, new module `hostpack.py`: one host->device transfer per dtype per step, unpacked
  by constant slices inside the region). Kept as scaffold built them: SP launch handling (is_sp, SP_TQ, `_sp_slots`),
  the `_check_warm` call, rmask / a_out semantics (a_out is reused while the row bucket R stays).
  Step pipelining (design v2, 2026-12-04, lead go after j322; engine side engine2, scheduler / runner side scaffold):
  C1 B1 decode is 46.6 ms per step with ~10 ms of host launch work per step (4 block regions; j322). Today the device
  idles between steps for: the head's pair read-back + host argmax, the scheduler's complete / schedule, the step
  broadcast, begin() (~1 ms) and the first region's launch (~2.5 ms). Pipelining enqueues step N+1's regions while
  step N still runs, so the host work of N+1 hides under N's device time.
  - **Only the fed token ids depend on step N's result.** Every index tensor (positions, pages, slots, masks, head
    rows) depends on positions / pages only. The engine takes the fed ids of N+1 **on device** from N's head output:
    N's head pair [world * dp * Ts, 2] (per vocab shard max, argmax) stays on device; N+1's first block region turns it
    into token ids (argmax over the shard axis, lowest shard on ties = today's host rule) and selects each row's id by a
    host-built map (row -> index of the same request in N's sampled rows). No host read-back sits between N and N+1.
  - **Engine API (engine2):** `ErgoEngine.forward(batch, feed=None, sync=True)`. `sync=False` returns a `Pending`
    whose `.result()` gives today's {rid: token} (it reads the pair back then; the handle keeps step N's device
    buffers alive until then). `feed=<Pending of N>`: rows whose `SeqRows.tokens == [FEED]` (FEED = -1) take N's
    token of the same rid on device; other rows use their host tokens. Feeding needs the block decode path (C1:
    block 16); any other step (prefill, per-layer decode) resolves the feed on the host first (`.result()`), which is
    exactly today's behaviour.
  - **Scheduler / runner (scaffold):** look-ahead decode batch N+1 = N's decode rows at position + 1 with tokens
    [FEED], pages allocated one step ahead, admissions decided before N's tokens are known (C1: none while one request
    decodes). Runner loop: launch N (sync=False) -> build + broadcast N+1 -> launch N+1 (feed=N) -> N.result() ->
    complete(N) (stream / EOS) -> ... A request that ends at N (EOS in N's tokens, or length) is still in N+1: its
    N+1 token is dropped, its KV write at position +1 lands in its own still-held page, its pages are freed after N+1
    completes. Prefill / SP steps, KV ops (spill / fill) and admissions break the pipeline (run unpipelined).
    Rank-uniformity: every rank runs the same broadcast N+1 and the same feed flag (the broadcast StepBatch says it).
    **Built (scaffold, CPU):** `batch.FEED` (-1), `StepBatch.feed` (the feeding step id, 0 = none; the delta codec
    carries every extra StepBatch field), `ModelRunner.launch(batch, feed)` -> handle `.result()` (default:
    synchronous, feed resolved on the host by `resolve_feed`); `Scheduler.schedule_ahead(inflight)` (None = drain:
    unless decode-only, nothing prefilling / SP, no admission possible - waiting requests and a free sequence slot -,
    every live decoder has a row in `inflight`; requests whose last token is `inflight`'s are left out) and
    `Request.inflight` (steps emitted, not completed: `_release` on finish / cancel waits for 0); `service/steploop.py`
    `StepLoop` (serial, or pipelined with env `ERGO_PIPELINE=1`; the worker drains it before set / reset / stop);
    `NeuronRunner.launch` broadcasts `(kind, batch | delta, pipelined=True)` and runs `forward(feed=, sync=False)`,
    peers keep only their last handle (checked against `batch.feed`) and never read it back. The CPU stub runs
    pipelined steps lazily in launch order (a device queue) so early page release shows; tests/test_pipeline.py +
    test_service_stub `test_pipelined_service_exact`.
  - **Correctness:** tokens equal to the unpipelined engine (CPU multi-rank test: the scheduler's serial decode
    batches replayed with FEED tokens, launch N+1 before reading N); fr gate on device with pipelining on.
  - **Device cell:** decode_bench C1 B1 pipelined loop (launch N+1 with feed before reading N) vs serial, same
    process, interleaved. Expected gain: the per-step device idle, ~4-8 ms.
  Pipelined DSPARK verify (design v1, dspark, 2026-12-04; engine2 agreed with conditions (a)-(f) below, scaffold
  with the review points below; docs/perf/dspark.md):
  today a verify step (S = n + 1 one-token pieces of the C1 request, one per DP group) runs serially. The host needs
  step N's tokens g [S] and the accept count k = accept_len(d, g) before it can build N+1, because N+1's positions
  (p + k + 1 ..), its anchor g[k] and its drafts d' (the drafter's proposal from that anchor) all depend on k. So
  DSparkScheduler.schedule_ahead declines and the ~7 ms of host work per step that pipelining hides at C1
  (47 -> 40 ms plain) is paid on every verify step (~60.5 ms; 48-58 tok/s vs 40 ms plain pipelined).
  - **k on device.** At the end of step N (after the head, in the drafter region or the last block), the device
    computes:
    - g = argmax over the head pair's vocab shards per piece (lowest shard on ties: the host rule);
    - k = sum(cumprod(d == g[:n])), with d = N's drafts, which are themselves a device output of step N - 1;
    - the anchor g[k] and apos = p + k + 1.

    It then runs the drafter: the context write of positions p .. p + n (all S rows, as today), and the proposal
    from (g[k], apos). Every position-dependent drafter input is a host-built stack over k = 0 .. n selected by k on
    device: RoPE tables [n+1, N, D], query positions, and the ring mask bound apos. Outputs stay on device:
    g [S], k [1], d' [N].
  - **N+1 built for every k.** Piece t of N+1 lives in group (owner + t) % dp at position p + 1 + t + k: the group
    of a piece does not depend on k, only its position does.
    - begin() builds every position-dependent index of an "ahead verify" step for k = 0 .. n and stacks them
      ([n+1, ...]): rope cos / sin, local write slot, read slots / kpos / qpos, the CP decode wslot / lens /
      page tables (cp_fixed_pages: fixed shapes).
    - N+1's first block region selects variant k_dev (index_select on the stacks) and takes its token ids on
      device: piece 0 <- g[k], piece t <- d'[t - 1]. This generalises today's [FEED] map (feed_ids): each row's id
      comes from a device vector at a host-built index, plus k.
    - The page tables and rings cover the largest variant: positions up to p + 2n + 1. Host-side cost ~(n+1)x
      begin()'s index work, hidden under N's device time; the shipped bytes are small at C1.
  - **Scheduler (DSparkScheduler.schedule_ahead).** During a verify streak, with nothing else schedulable and the
    max_tokens / max_context budget allowing n + 1 more positions beyond the largest variant, it returns N+1:
    - the same pieces at base positions p + 1 + t, with tokens [FEED] and `spec = {rid: {"n": n, "ahead": True}}`,
      `feed = N.step`;
    - pages allocated up to p + 2n + 1 in the global stripes and every used group's ring;
    - inflight += 1.

    complete(N) learns g and k from N's result and emits g[:k+1], cut at EOS / length. It sets r.pos = p + k + 1:
    the same k the device used, so N+1 is consistent. A request that ends at N keeps N+1 in flight: N+1's tokens
    are dropped and its KV writes land in pages it still holds, released when N+1 completes (the [FEED] rule).
    schedule_ahead declines (drain) on: a streak start (lsync), an admission / arrival, prefill, KV ops, or a
    budget that would change n.
  - **Engine API.** `forward(batch, feed=<Pending of N>, sync=False)` as today.
    - The Pending of a verify step also carries the device g / k / d' (its .result() reads them back:
      SpecOut(tokens=g, drafts=d') plus k).
    - An "ahead verify" batch uses the k-variant select in place of the per-row FEED map.
    - Graphs: one more first-block variant (stacked indices + select) and the accept / draft region. Uniform over
      ranks (k is the same everywhere: every rank sees the same all-gathered pair).
  - **Correctness:** pipelined verify must give the tokens of serial dspark, which equal plain greedy. CPU test:
    StepLoop pipelined vs serial on the 8-rank engine with oracle drafts (all-accept / none / mixed / EOS inside an
    accepted run), as test_steploop_pipelined_equals_serial.
  - **Expected:** a verify step loses its host gap (~7 ms, plus the ~1 ms drafts read-back), about 60.5 -> 53 ms at
    S = 4: 55-66 tok/s vs 25 pipelined plain (2.2-2.6x).
  - **engine2's review conditions** (2026-12-04, agreed):
    - (a) **Select in every block region of the step.** All four block16 regions take the step's idx, so the stacked
      [n+1, ...] idx plus k_dev go to each block, and one helper at the top of block_body selects variant k for
      every consumer (local rope / slots / kpos / qpos, CP wslot / kslot / pagesR / lens).
    - (b) **CP fixed tables stay static-shaped with a leading [n+1] axis.** Rank-uniform: every rank builds all
      n+1 variants with the same Br / n / dyn, so _part_shape takes the max over the variants. Shared host parts
      (page tables, groups) are computed once; host begin() is then ~(n+1)x today's ~1 ms, hidden under the
      previous step.
    - (c) **k_dev crosses regions only.** It comes from the previous step's head pair, the output of an earlier
      region. Never feed a collective output back into the region that produced it: the multi-row bug.
    - (d) **Accept / draft stays its own region right after the head** in v1. It is measurable, and with pipelining
      its launch is hidden; only its ~0.2 ms device floor remains. Folding it into the last block (graph and HBM
      bloat) is later, if that floor shows up.
    - (e) **Rejected drafts' KV is never read before it is rewritten.** A verify step writes all S pieces' K/V.
      Variant k's kpos / lens / masks cap at p + k + 1 (local ring, CP stripes), so positions > p + k written by
      rejected pieces are invisible until the next block rewrites them.
    - (f) **The FEED-map generalisation is a strict superset.** n = 0 / no spec keeps today's feed_ids path with no
      new graph inputs: the plain pipelined graphs do not change.
  - **scaffold's review points** (2026-12-04, agreed):
    - **Positions from r.pos.** N+2 is built from r.pos after complete(N+1) (StepLoop runs complete(N) before
      schedule_ahead(N+1)), never from the in-flight batch's rows: their s.end is the base position, not
      p + k + 1 + t.
    - **Reservations, not only allocation.** The extra n+1 positions and the extra ring page per group must fit
      reserve_g / reserve_s and the per-group ring reservation, near max_context and the span limit. Otherwise
      schedule_ahead declines (drain); it never takes an unreserved page (`_alloc_g` asserts).
    - **EOS / length inside g[:k+1] with N+1 in flight:** complete(N) cuts and sets finish. The inflight rule frees
      after N+1 (rings inside `_release`), and the next schedule_ahead sees r.finish and declines.
    - **Delta codec:** spec {"n", "ahead"} and feed ride generically. An ahead-verify step carries feed = N.step
      exactly like a plain [FEED] step (the peers check it).
    - **SpecStubRunner** gets its own lazy in-order `launch` / Pending (as ErgoStubRunner's). At execution it
      resolves the ahead variant from N's k / g / d' as the device will (`resolve_feed` knows plain [FEED] rows
      only).
    - **Tests:** pipelined verify == serial verify == reference, all through tests/test_pipeline.py's `drive()`
      with hooks, with out_l / out_g at zero, kv.check() every step and no ring pages left. Cases:
      - k = n, k = 0, and k < n on consecutive steps;
      - EOS inside an accepted run while N+1 is in flight;
      - cancel mid-streak;
      - a max_tokens cut of n (drain, then serial);
      - an arrival mid-streak.
  - **Owners:**
    - dspark: the device accept + drafter region with k-selected inputs, DSparkScheduler.schedule_ahead, CPU tests.
    - engine2: begin()'s k-variant stacks, the first-block select + id map, Pending carrying g / k / d'.
    - scaffold: nothing new in StepLoop. The runner's launch / Pending already pass through; the stub runner gets the
      ahead path.
  - **Built** (dspark, dev/dspark, 2026-12-05; engine2 drafted it out to dspark, for engine2's review):
    - `NeuronOps.begin`: an ahead verify step (`_ahead_spec`) builds the decode launch's idx for k = 0 .. n with the
      pieces shifted by k (local rows / RoPE / slots / keys, `_spec_begin`'s verify write slots, the CP decode index
      per variant: `cp_attn.decode_index(shape_seqs=` the largest variant's rows`, force_spl=` the split gate over all
      variants`)`) and stacks them (`_kstack`); `self._kstk` = the stacked launches.
    - `block_body(kprev=, kstk=, kahead=, spec_feed=)`: `kdev = kprev[kahead]`, ONE `_ksel` of variant k for every
      consumer at the top, in every block region; the first block embeds `spec_feed_ids(kprev, tmh)`. Defaults keep
      the plain graphs unchanged (tools/graph_keys_cpu CK_FEED=1: the FX code of every plain / [FEED] graph equals
      main's on all 8 ranks, modulo the NKI wrapper's per-process constant_args_key).
    - `ErgoEngine.forward(feed=SpecPending)`: the device path when `can_feed()` (`_forward(spec_feed=True)`: kprev =
      the previous drafter output to every block and to the drafter), else `_resolve_ahead` (host: a serial verify at
      base + k). A spec step with sync=False returns `SpecPending` (ergo/dspark/drafter.py: .result() = after_step,
      .dev_out = [drafts | k | g] on device).
    - Drafter: V = n + 1 k'-variants of its ctx / RoPE / slot / query-position inputs selected by `prev[N]`; the
      accept compares against `prev[:N]` (the drafts the step verifies).
    - Warm-up: case "spec_ahead" (ERGO_DSPARK_AHEAD=1; `warmup._forward_case` -> `drafter.warm_ahead`: a verify
      launched async + the ahead step fed from it). decode_bench "dspark": {"ahead": 1} -> row["ahead"]["step_ms"].
    - CPU: ergo/dspark/tests/test_dspark_ahead_cpu.py (8 ranks, CP, block 4): pipelined == serial dspark == plain
      greedy with oracle drafts (every k = 0 .. 3 ran; all ahead steps fed on device), the drafter's own drafts, an
      EOS inside an accepted run while the next step is in flight, and the ahead warm-up.
  Decode [a | x] world all-reduce (moe + engine2, 2026-12-04): PARKED (lead). Replacing each decode layer's o-proj
  all-reduce over attn_tp + the MoE input all-gather over attn_dp with ONE world all-reduce of [T, a | x] is near
  break-even by the in-region per-call costs at R 1 (j288, slope of 1 vs 8 chained calls): attn_tp all-reduce 17 us +
  MoE gather 50 us = 67 us vs world all-reduce [4, 16384] fp32 ~64 us (moe's standalone j282 timings, 95 + 76 vs 125,
  include launch floors). moe's MoE side (ax_all= / own= kwargs, af30ba6) stays available; the attention side is not
  built.
- moe agent (C1 EP8 x ETP8 + NKI MoE): new module `ergo/neuron/engine/moe_etp.py`; may edit `neuron_ops.py`
  `_moe_nki`, `_nki_moe_init`, the `moe_*_body` functions and the `moe_tp == 1` assert / MoE dispatch in `layer` /
  `block_body`, `layout.py` (presets such as `v1lite-c1`), `make_coll` (add the `moe_tp` group), `weights.py` only for
  expert-TP loading. Approved: pad each rank's owned token set to ceil(R / tp) in `_moe_nki`.

**Rank maps** (`LayoutConfig.rank_map`, `moe_cells`; cells from the attn agent's measurements, "Rank maps for
collectives"): `v0-c32` uses `rank_map="chipstride8"` (TP8 = one core per chip on 8 chips, CP8 = chips j, j+8);
`v1-c32` / `v1-c1` use the linear map (TP16 = 16 consecutive cores, CP4 = stride 16, KV-split pairs adjacent);
`v1-c1`'s MoE uses `moe_cells="chipstride8"` (ETP8 = one core per chip, EP8 = chip pair). `NeuronRunner` places rank r
on `layout.rank_to_core(r)`; `layout.core_groups(kind)` gives the hardware cells. Stride-8 cells never run.

**MoE NKI path** (`moe_impl="nki"`, runtime option): the moe agent's `ops/moe_device.py` — router kernel; decode
(R <= 16 rows) = EP decode kernel -> fp32 partial, all-reduced with the shared-expert partial; prefill = option A
(prefill kernel writes the equal-split all-to-all send buffer, `coll.a2a(send, "moe_ep")`, owner-side sum for the
rank's tokens t % world == rank, all-gather back, v0 rows being replicated). Tables are built on the host from the
router output (C = max(64, 4x mean routes per pair), W = E_L + 2x mean items); overflow is logged.

**v0 Neuron ops** (`neuron_ops.NeuronOps`, bring-up): plain torch ops in compiled regions (one NEFF per region:
attention per prefill sequence / per decode batch, FFN per layer, embed, head), in-graph collectives, synthetic
full-dims weights (`synth.py`: per-128-row-block seeded, FP8 E4M3 experts with per-output-channel power-of-two
scales), restricted to `attn_dp == 1` layouts (`bringup4`, `bringup8`). The DP/CP plumbing of layout v0 and the NKI
kernels (attention decode/prefill, FP8 expert FFN) replace region bodies next. Bring-up driver:
`python -m ergo.neuron.engine.bringup device --world N` (job) and `... ref --run run.pkl` (CPU replay + compare);
results in docs/perf/engine-bringup.md.

**Step broadcast: delta StepBatch (scaffold, design 2026-12-04; operator: host overhead).** Today rank 0
pickles the whole `StepBatch` to the 63 peers every step (`runner.step` -> `broadcast_object_list`), including every
sequence's full global page table (`SeqRows.gpages`: 2048 ints per 1M-token sequence per stripe group, x 8 rows at
C32) and its local window pages. Plan:
- Wire format `StepDelta` (pure Python, `batch.py`): `step` (id), `prev` (the step id it applies to), `kind`, `ops`,
  and per sequence of the step: `rid, group, start, tokens, sample` plus `g_base, g_new` (the global pages appended
  since the last step this rid ran: `gpages[g_base:]`), `lbase, l_new` (local pages for indices not sent before), and
  `full` (the whole tables: a new rid, a resync); `drop` = rids finished / cancelled since the last step.
- Every rank keeps `tables[rid] = (gpages, {local page index -> page})`; `expand(delta) -> StepBatch` rebuilds the exact
  `SeqRows` the engine sees today (engine, begin() and the kernels unchanged). Rank 0 encodes from the scheduler's
  StepBatch against its record of what it sent, so it never diverges from its own scheduler.
- Consistency: peers check `delta.prev == last applied step`; a mismatch raises (a bug, not a recoverable state).
  `full` for a rid on its first step after admission, after a prefix-cache hit (shared pages), and on every rank after
  `reset` (tables cleared, all rids full); `ERGO_STEP_FULL_EVERY=N` (default 0 = never) forces a full step for a
  cross-check: the peer compares its expanded tables with the full ones and raises on a difference.
- Pipelining (engine2: step N+1's begin() during step N) consumes the expanded `StepBatch`, so the two compose: the
  delta is applied (tables updated) before begin() of that step; begin() never reads tables of a later step.
- Measurement: StepBatch pickle bytes and the rank-0 step-to-step gap (`ERGO_STEP_TRACE` gains `bytes`, `gap_ms`),
  before / after, at C32 with long contexts (8 x 128k+) and at C1 (j232: 2 ms median gap).

## Engine weights and warm-up
_Owner: engine2. Status: draft (2026-12-03). Code: `ergo/neuron/engine/{weights,warmup}.py`; tests
`tests/test_engine_{weights,warmup}.py`; results: docs/perf/engine-weights-warmup.md._

**Weights spec** (`$ERGO_WEIGHTS` for `NeuronRunner`, `--weights` for `bringup` / `warmup`):
- `synth:<layers>:<seed>`: synthetic full-dims weights.
- `shards:<shard_dir>[:<layers>]`: the real pre-sharded checkpoint, e.g.
  `shards:/scratch/models/ergo/shards-bringup8:4` for layers 0-3. `<layers>` is `4`, `0-3` or `0,1,2,3`.

The shard directory must have been pre-sharded for the engine's layout. `tools/preshard.py --layout <preset>` takes
seconds when the pool already holds the files. Shard dirs on disk: `shards-c32-v0`, `shards-v1-c32`, `shards-v1-c1`,
`shards-bringup8` (TP8 / EP8 / dense, lm TP8; 8 ranks).

**API:**
- `weights.load_shards(shard_dir, rank, layers=None, device=None, prepare=None) -> ({rank-local name: tensor},
  LoadStats)`.
  - Names and layouts are the weights agent's (`ergo/weights/shard.py`).
  - Attention tensors are already `attn_ref.RankWeights` layout: input-major W_qkv with ROPE_PERM, W_out. No hook is
    needed.
  - MoE layout hook: `prepare=weights.prepare_moe_kernel`. It runs `moe_device.ep_layer_weights` on the CPU per layer
    and gives `L{i}.moek.{up, up_s2t, down, ds, nw, gate_b, bias_r}`, the same bytes as the canonical arrays.
- **v1 ops should consume this dict directly.**
  - `weights.synth_rank_tensors(synth, layout, rank, layers)` gives the same dict from synthetic weights, for
    development without loading the checkpoint.
  - The embedding stays on the host: `ergo.weights.shard.HostEmbedding(fp8_dir).gather(ids) -> [T, 8192] F32`.
- `weights.rank_weights(spec, layout, rank) -> (cfg truncated to the spec's layers, weights object, info)`.
  - For `shards:` the object is a `ShardWeights`: the loaded shards behind the `Synth` interface the v0 `NeuronOps`
    reads, with exact un-permute / transposes on the CPU. So v0 runs real weights unchanged.
  - Call `.release()` after the ops copied them to the device.
  - `verify_ops_weights(ops, sw)` is the bit-exact device-vs-CPU sample.

**Warm-up** (`warmup.py`):
- `plan(prof, ops, decode_buckets, chunks, ctx) -> (cases, summary)`.
  - Cases are decode (B rows at context ctx) and prefill (an n-row chunk ending at ctx), deduplicated by
    `ops.shape_key(case)`.
  - `ops.warmup_ctx(max_context)` lists the context buckets the ops compile. The v0 rules are built in.
  - **v1 ops: please implement both** so the plan matches your graphs.
- `run_warmup(engine, cases, rank, world, ...)` has two phases:
  - Phase A: rank-split tracing inside the toolchain's `native_precompile()` scope (compiles queued, concurrent),
    then a barrier.
  - Phase B: a lockstep load + run of every case, then `ops.reset()`.
  - It reports per-graph lowering / compile / NEFF-load seconds and NEFF-cache hits.
- Device driver: `python -m ergo.neuron.engine.warmup device --world N --weights ...`.
- NEFFs do not depend on weight values, and the per-layer regions are shared by all layers of a kind. So a truncated
  model (layers 0-3) at the serving layout warms the full engine.

### Context parallelism of the global layers (engine2; `cp_attn.py`, preset `v1cp-c32`)
_Status: draft (2026-12-03). CPU multi-rank test vs RefOps: `ergo/neuron/tests/test_neuron_ops_dp_cpu.py`
(CP cases). Device driver: `python -m ergo.neuron.engine.cp_check device|ref`. Results:
docs/perf/engine-weights-warmup.md section 4._

**When it is on.** A layout with `global_cp_over_dp=True` and `attn_cp == 1` gives cp = attn_dp. The CP group of a
rank is the `global_cp` mesh: the same TP position in every DP group, stride attn_tp (stride 16 at v1). The KV-split
pair still replicates its head; `kv_split` is not built yet.

**Page ownership (scheduler).**
- `kvcache.GlobalPool(pages_per_stripe, cp)` is shared by the replica's `KVGroup`s.
- Page id G lives on stripe G % cp, which is the DP group whose ranks hold it, at local page G // cp of their global
  pools.
- Logical page j of a sequence is always allocated from stripe j % cp: `KVGroup.alloc_g(stripe)`. So each rank holds
  the pages j = g (mod cp) of every sequence. Its valid keys up to position p are the first
  `attn_cp.n_local(p, g, cp)` slots of its local page list.
- `Scheduler(..., cp=attn_dp)` keeps reservations per stripe and evicts across groups (leaves first, any stripe,
  until the stripe has a page). `max_span_pages()` = global_pages x cp.
- `kv_capacity()["cp"]` carries cp. The frontend's KV-capacity 400 check multiplies by it.
- With cp = 1 nothing changes: the same ids, op lists and accounting.

**KV split across the TP pair (preset `v1cps-c32`, `kv_split=True`; CPU-tested, device pending).**
- The two ranks of a TP16 pair share a KV head. With the split they hold alternate stripes of its global pages, so a
  replica has stripes = 2 x attn_dp = 8.
- Page j of a sequence is on stripe s = j % 8: DP group s % 4, pair position s // 4. Rank (g, t) holds stripe
  g + 4 (t % 2). The scheduler runs with `cp = 8` (`kv_capacity()["cp"]`) and routes global ops to group s % 4;
  `run_ops` skips the pair partner's stripe.
- Per global layer the pair all-gathers its queries ([n, 4, D] -> [n, 8, D]; group `kv_split`, adjacent ranks). The
  CP4 flow runs as before but with 8 heads over half the pages.
- After the all-to-all of partials, the pair all-gathers them. Each rank merges its own 4 heads (`hsel`) over the
  8 stripes.
- Local layers are unchanged (replicated in the pair).

**Gated split (`kv_split_from`, `kv_split_rep_pages`; preset `v1cpsg-c32`; CPU-tested).**
- Placement is one map, `ergo/neuron/engine/stripes.StripeMap`, used by both the scheduler's pool and the engine:
  - a sequence's pages before `kv_split_from` are replicated in the pair, on CP stripe j % 4, in a region of
    `kv_split_rep_pages` pages per rank;
  - the rest are split over 8 stripes in the remaining pages.
- Allocation keys: 4 replicated keys + 8 split keys. `GlobalPool` keeps one free list per key, and the scheduler
  reserves per key.
- Per global layer, the "rep" part (own 4 heads, CP4) always runs. The "spl" part (pair gathers + 8 heads) runs only
  when some row of the step reaches a split page; that decision is the same on every rank.
- Every part attends only its rows with keys (`ridx`). In C1 that is 1 of the 4 gathered rows.
- `kv_capacity()` reports `split_from`, `split_rep` and `max_span_pages`; the frontend's 400 check uses the latter.
- Presets: `v1cp-c32` = everything replicated; `v1cps-c32` = everything split; `v1cpsg-c32` = split beyond 256k
  tokens, 1281 replicated + 768 split pages per rank at 2050 global pages.

**FP8 global KV (operator decision 2026-12-03; proposal by engine2, agreed with attn 2026-12-03).**
- Scope: the 16 global layers only (local layers stay BF16). Switch: layout field `global_kv_dtype`
  ("bf16" | "fp8"). Subject to the tiered per-token gates and the needle checks on device.
- Pools per rank and global layer:
  - `K8`, `V8`: `float8_e4m3fn` `[P, 128, D]` with the same page / slot addressing as today;
  - `Ks`, `Vs`: fp32 `[P, 128]`, one scale per token (per KV head; a rank holds one head).
  - Page cost: 0.5 MiB + 16 KiB per rank for all 16 layers (bf16: 1 MiB), so about 1.94x the tokens per byte.
- Quantize on write (engine, prefill and decode, in the regions that write the new tokens; `kvquant.quantize`):
  - per token row x [D]: `s = max(amax|x| / 240, 2^-60)`;
  - `x8 = clamp(x / s, -240, 240).to(float8_e4m3fn)` (round to nearest even; 240 = Trainium's IEEE-style E4M3
    max, so the bytes mean the same on CPU and device);
  - dequant: `x = x8.float() * s`.
- Per-token scales fit token-by-token decode writes (no page-level rescaling). In attention they fold into per-key
  factors: scores `q . k_t = (q . k8_t) * Ks_t`, values `sum_t p_t v_t = sum_t (p_t * Vs_t) v8_t`.
- Kernels (attn; simulator-checked vs the dequantized reference at 0.28-0.42 %, device rows: docs/perf/attention.md):
  - `decode_gather_kernel(qT, K, V, pagesT, lens, Ks=None, Vs=None, ...)` and `decode_gather_dyn_kernel(qT, K, V,
    pagesR, lens, trips=None, Ks=None, Vs=None, ...)`: K / V `float8_e4m3fn` (or uint8 bytes) `[P, 128, D]` (a view of
    the `[P*128, 1, D]` pool), Ks / Vs `[P, 128]` fp32; same outputs. Args: `gather_args(..., Ks=Ks, Vs=Vs)` /
    `gather_args_dyn(..., Ks=Ks, Vs=Vs)`. Ks / Vs None = bf16 pools (unchanged).
  - In-kernel: fp8 gathers (half the bytes), fp8 K transposes (bit exact), fp8 x bf16 TensorE matmuls; the scale rows
    are gathered at the same page ids; scores x Ks before the mask, P x Vs before P.V. No dequant pass.
  - Prefill: the engine page-gathers FP8 pages and their scales and dequantizes to bf16 in the chunk region, so
    `prefill_cp_flat_kernel` is unchanged (attn may fuse the dequant later).
- Host tier: spill / fill copy `K8`, `V8` and the scale rows of the page.
- Storage (attn, main 600a126; j393 / j407): the pools ARE `float8_e4m3fn` on device (`cp_attn.KV8_STORE` "f8",
  env `ERGO_KV8_STORE`; "u8" = the earlier uint8 storage, A/B only), allocated as uint8 zeros viewed as fp8. Writes
  go through `cp_attn._put8` (fp8 `index_copy_` on device: 0.024 ms per layer vs 2.46 ms through uint8; uint8 views on
  CPU, where torch has no fp8 `index_copy_`). Do not `.view()` fp8 data as uint8 / int32 on device for a kernel input
  or a further view: neuronx lowers it as a value convert, not a bitcast (j393).
- Known behaviour (dspark, j483 / j493 / j500, docs/perf/dspark.md section 12): FP8 global KV decoding is batch-
  composition sensitive at low-margin positions (a request decoding alone or as a verify block gets different late
  tokens than with neighbours; 2 of 8 requests at output 30 / 35 of 40 on 4 layers). BF16 global KV is not (same
  test: exact). It is not the per-token scale: committed E4M3 bytes are equal (CPU), and `ERGO_KV8_BF16IN=1`
  (`kvquant`: quantize from the bf16-rounded K / V, default off) leaves the device result unchanged. Engine2 / attn /
  moe: treat FP8 decode as non-batch-invariant until localized; the fr tiers are the judge.
- Split decode steps (attn, cp_attn): with `QKV1` a step with split pages runs one global_cp all-gather of [q | k | v]
  and the pair all-gather of the gathered queries; `ERGO_CP_SPL_MERGE=1` (default off until a merge-on cp_check)
  attends in ONE part: rank (g, u) H 8 over its parity half of each row's replicated pages plus its split pages
  (decode_index only; j407: -1.7 ms per global layer on split steps).

**KV ops when cp > 1.**
- `StepBatch.ops[g]` holds the ops the ranks of group g must run, in scheduler order:
  - global spill / fill go to the stripe owner (page % cp);
  - local ops go to their group;
  - hfree goes to every group.
- Host ids are made unique per group: hid x groups + group.
- `NeuronOps.run_ops` maps a global page to its local page G // cp.
- RefOps replays use one global tensor shared by the groups' `KVPools`, with host stores per group.

**Per global layer and attention launch.** Every rank runs the same launches, with shapes as maxima over the groups.
- Q (scaled), K and V of the group's rows are all-gathered over global_cp. Each new token's K/V is written by the owner
  of its page; every other rank writes it to the scratch slot.
- Each rank computes partials (o unnormalised, m, l) for all cp x rows over its own pages:
  - decode: `attn_decode_long.decode_gather_kernel` with page tables in power-of-two buckets (multiples of 128 pages),
    the 2 programs combined;
  - prefill: `kv_pages.page_gather_kernel` + `attn_prefill_cp.prefill_cp_flat_kernel` with per-query bounds
    [0, n_local), at most 256 local pages per call (`ERGO_CP_FLAT_PAGES`), LSE-combined.
- The partials go back by all-to-all over global_cp, then an LSE merge, the o-proj partial, and the all-reduce over
  attn_tp.
- This runs in the per-layer path (`cp_attn_body` region) and inside `block_body`.
- CPU runs use torch twins with the same (o, m, l) convention.

## Service / KV layout
_Owner: scaffold. Status: draft (2026-12-02). Code: `ergo/service/`; tests `tests/test_scheduler.py`,
`tests/test_service_stub.py`, `tests/test_tokenizer.py`._

- `python -m ergo.service --profile P --host H --port N [--log-dir D] [--meta-dir M]`: aiohttp frontend (no torch) +
  one worker process per replica (`ergo.service.worker`: scheduler + model runner). Profiles in
  `ergo/service/settings.py`: `STUB` (CPU stub runner, max context 1,048,576), `STUB_SMALL`, `REF_TINY` (CPU engine,
  `$ERGO_REF_MODEL_DIR`), `C32` / `C1` (runner `neuron`, placeholder layout / pools until the simulator decides);
  `ERGO_PROFILE_OVERRIDES="field=value,..."` overrides fields.
- Endpoints: `/health`, `/config`, `/state` (per-replica scheduler + KV stats), `/v1/models`, `/v1/completions`,
  `/v1/chat/completions` (SSE streaming, one event per token). Greedy only (no temperature = greedy, the AgentX
  harness sends none). Chat output split: `delta.reasoning_content` until `<ctrl2>`, then `delta.content`,
  `<ctrl3>{json}<ctrl4>` -> `delta.tool_calls`; EOS ids `[1, 248]` stop unless `ignore_eos`. Usage includes
  `prompt_tokens_details.cached_tokens`. `cache_salt` isolates prefix sharing. Requests whose span exceeds a DP
  group's KV capacity get HTTP 400 (never queued forever).
- Tokenizer: `/scratch/models/ergo-meta` (tokenizer.json, tokenizer_config.json, chat_template.jinja, config.json,
  generation_config.json; sha256-checked copies of the HF repo files), via the reference agent's
  `ergo.reference.tokenizer` (no transformers). Generation prompt `\nAssistant<ctrl0><ctrl1>` (`<ctrl2>` appended
  with `enable_thinking=false`).
- **KV layout (per attention-DP group)**: page = 128 tokens. Global pool (16 global layers, positional page table,
  refcounted pages shared by prefix reuse, host-offloadable) and local pool (48 sliding layers; each live sequence
  keeps a ring of its last 5 page indices; complete pages are immutable). **Prefix cache**: one node per complete
  prompt page (chained blake2b hash of salt + tokens, exact token check), inserted when a prompt's prefill completes;
  a node may also hold the *window* = the 4 local pages before its boundary (retained by reference, no copy). A
  request resumes at the deepest boundary 128 m < its prompt length with nodes 1..m present (device or host) and a
  window at m; it shares those global pages and starts its ring from the window. Eviction: LRU leaf nodes held only
  by the cache (spilled to the host tier when `host_pages > 0`, filled back on a hit); LRU windows under local-pool
  pressure. Admission reserves the global pages of the request's whole span (prompt + max_tokens) minus the reused
  ones, and a constant local budget (ring + one chunk); sessions are sticky to the DP group (and replica) holding
  their prefix.
- Scheduler policy: continuous batching; prefill chunks of `prefill_chunk` tokens per DP group per step; `mixed`
  (prefill + decode rows in one step) or alternating (decode first, a prefill step every `prefill_every` decode
  steps while prefills wait); decode rows capped at `max_decode_rows` per group.
- AgentX shape (real harness, `agentx-harness 1.0.13`, uncapped corpus, offline) against the CPU stub:
  `scripts/agentx-stub.sh --unsafe-override` (60 s, C 4; < 900 s needs the override, which marks the run
  `submission_valid=false`). 2026-12-02: harness exit 0, 28 requests, 0 % errors, prompt cache read 87.6 %, inputs
  17k-54k tokens; prompts up to 433k tokens were served in warm-up (evidence `~/ergo-work/scaffold-evidence/agentx-stub-20261202`).

## Simulator presets
_Owner: sim agent. Status: v0 (2026-12-02)._

- **Simulator**: local ServingStudioSim `~/sim`, branch `trn2-ergo` (from b1b91185, the Trn2 + GLM checkout). Arch
  `ergo_neuron_fp8` (`simulator/src/arch/ergo_neuron_fp8.rs`, knobs `ErgoNeuronSpec` in `arch/config.rs`): world 64,
  `attn_tp`, `global_cp` (DP groups a global layer's KV is striped over), `kv_split` (TP > 8: split a KV head by
  context instead of replicating), `moe_dispatch` (`all_gather` | `all_to_all`), prefill/decode buckets, host model
  (GLM R18 fit), `kind_time_scale` what-ifs. Worker `chunked_prefill` with `prefix_host_tier_gb` (host-DRAM prefix
  tier per core). Sweeps and results: `~/ergo-sim-runs` (AgentX driver `~/ergo-sim-runs/agentx/tools/scenario.py`).
- **Kinds the engine maps to** (per rank, one layer): `gqa_proj(num_tokens; q/kv heads)` = norm + QKV + QK-norm +
  RoPE + o-proj + KV write; `gqa_decode(batch_size, context_len; window)` = attention core (global: the rank's CP
  stripe); `gqa_prefill(num_tokens, context_len; window)`; `moe_partial(num_tokens = world-gathered rows)` = router
  (own rows) + busiest core's routed experts + shared-expert shard; `dense_ffn_partial(num_tokens; intermediate)`;
  `lm_head`, `embed`; `all_gather` / `reduce_scatter` (`num_gpus`, `fabric` neuron_c4 = whole chips, neuron_c1 = one
  core per chip, `message_size_bytes` per rank).
- **Feeding measured rows**: in `~/sim`, `uv run --no-sync python tools/neuron-bench-import/ergo_rows.py --bench
  rows.jsonl`. One JSON line per measurement: `{"kind": "<kind>", "args": {<the kind's args exactly, e.g.
  "batch_size": 32, "context_len": 32768, "num_q_heads": 8, "num_kv_heads": 1, "head_dim": 128, "window": 0,
  "dtype": "bf16">}, "device_ms": <median device ms of one call on one LNC2 core>, "job": "j..", "commit": ".."}`. A
  measured row replaces the estimate of that cell and rescales the estimates of the same series. Today's rows are
  fits of j10/j15 (attention) and j14/j17 (MoE) coded in `ergo_rows.py`; the measured-vs-estimated table is in
  docs/DESIGN.md "Layout decision".
- **LayoutConfig mapping**: sim `attn_tp` = `attn_tp`; `global_cp` = `attn_cp` (global layers only); `dp = 64 /
  attn_tp` (local layers, request ownership); `moe_ep = 64` (all_gather dispatch: shared expert / dense layer 0
  TP64).

## Device jobs (ergo-bringup)
_Owner: scaffold. Validated 2026-12-02 22:13 UTC: check j4 passed (CPU tests + NKI smoke exact on all 64 cores, 169 s),
measure j5 ok, command j6 (env / mounts / outputs probe) ok._

The NeuronCores are only ever used inside `vibesys-cli` jobs. The task `.vibesys/tasks/ergo-bringup` is a
**bring-up harness, not an optimization target** (never `optimize` / `promote` it). It is on `main` (merged from branch
`vibesys-task/ergo-bringup`), so every branch created from `main` after `59c76cc` can run device jobs; the CLI reads
the task and the code from the **commit** you submit (committed state only; it need not be pushed).

```bash
V=~/.local/opt/vibesys-cli-main/vibesys-cli
cd ~/ergo-trn2.worktrees/<you>          # the CLI finds the repo from the current directory
git commit ...                          # jobs run a clean checkout of the commit
$V submit command HEAD --task ergo-bringup --image harness --gpus 4 --timeout 45m --outputs \
   --agent <you> --note "<what it measures and what you predict>" -- \
   bash -c 'export NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((20000 + RANDOM % 20000)); \
            python -m ergo.neuron.bench.my_bench --out "$VIBESYS_ARTIFACTS_DIR/my_bench.jsonl"'
$V wait jN --task ergo-bringup --timeout 60m       # exit 0 = job succeeded
$V logs jN --task ergo-bringup                     # stdout + stderr
$V outputs jN --task ergo-bringup --to logs/jN     # copies what the job left in $VIBESYS_ARTIFACTS_DIR
$V jobs --task ergo-bringup                        # the queue (one job runs at a time on the node)
```

What a job sees (measured in j6):
- Image: the task's Dockerfile (= `docker/Dockerfile`, i.e. `ergo-dev:local`'s content; the CLI builds and tags its
  own copy). User uid 1000, `HOME=/tmp`, cwd = the clean checkout root (so `python -m ergo....` imports the repo).
- `--image harness` is required (the task image). `--gpus N` = N logical NeuronCores (LNC2), the CLI picks them and
  sets `NEURON_RT_VISIBLE_CORES` as a **comma list** (e.g. `0,1,2,3`); `--gpus 64` = the whole node.
- **Always set `NEURON_RT_ROOT_COMM_ID`** (any free `127.0.0.1:port`, distinct per job): the TorchNeuron lite runtime
  refuses NEFFs with collective setup without it — even a single-kernel graph failed in j2.
- **One process per NeuronCore.** A single process driving several `neuron:i` devices failed (j3: NEFFs load on lnc 0
  only, "Tensor allocated on HBM n was passed to a model loaded on lnc 0"). Run one process per core, each with
  `NEURON_RT_VISIBLE_CORES=<its core>` (see `.vibesys/tasks/ergo-bringup/evaluator/device_smoke.py`), or SPMD ranks.
- GLM lesson: 32-core collective jobs placed on devices 32-63 abort at NEFF load; for 32-core collectives submit
  `--gpus 64` and set `NEURON_RT_VISIBLE_CORES=0-31` yourself.
- Compile cache: `/cache` -> `/vibesys/cache` (persistent per image, shared by all jobs; never purge it). The first
  compile of a tiny NKI graph took ~30 s, cached ~3 s per process.
- Outputs: files written under `$VIBESYS_ARTIFACTS_DIR` (`/vibesys/artifacts`) are kept with `--outputs` (at most
  1000 files, 256 MiB); everything else in the container is discarded.
- Timeout: always pass `--timeout` (the daemon default is 30 min); the job is killed at the limit.
- **Model weights: NOT visible yet.** Jobs get only the operator mount `glm-model` (`VIBESYS_MOUNTS=glm-model`,
  host `/scratch/models/GLM-5.3-Flash`). The image links `/scratch/models/ergo -> /vibesys/mounts/ergo-model`, which
  needs the operator to add to `~/.config/vibesys/cli.toml` under `[placements.trn.resources.mounts]`:
  `ergo-model = "/scratch/models/ergo"` and restart the daemon. After that, host paths `/scratch/models/ergo/...`
  are the same inside jobs (read-only).
- Busy cores: device profiles can leak driver memory on their cores; end a profiling job with a plain run on the same
  cores (GLM lesson).

## Image and CPU tests
_Owner: scaffold._
- Image: `ergo-dev:local`, built from `docker/Dockerfile`:
  `sg docker -c "docker build -t ergo-dev:local -f docker/Dockerfile docker"`. Neuron SDK 2.33 DLC (Python 3.14,
  torch 2.13, nki 0.7, neuronx-cc), `nkilib` (nki-library 2.33), safetensors, tokenizers, aiohttp, jinja2, pytest;
  AgentX harness venv at `$AGENTX_VENV` (`/opt/agentx/venv/bin/agentx`), corpus at `$AGENTX_HF_HOME`.
- Paths in the image: `/scratch/models/ergo` -> `/vibesys/mounts/ergo-model`; compile cache `/cache` ->
  `/vibesys/cache`; env `ERGO_MODEL_DIR=/scratch/models/ergo/mxfp4`, `ERGO_META_DIR=/scratch/models/ergo/meta`.
- CPU tests: `scripts/cpu-tests.sh [pytest args]` (runs `python -m pytest` inside `ergo-dev:local` with the repo
  mounted read-only at /work, no NeuronCores). Inside a container/job: `python -m pytest -q tests ergo`.
  Tests that need a device must be marked `@pytest.mark.device` (skipped by the CPU runner).
