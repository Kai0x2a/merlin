# Truncated-engine bring-up on device (v0 torch-op regions)

Owner: scaffold. Code: `ergo/neuron/engine/{bringup,neuron_ops,synth,model,runner}.py`.

## What ran
- Model: the first **4 layers of Ergo at full dims** (hidden 8192, 64 Q / 8 KV heads, vocab 262,144): layer 0 dense
  (local), layers 1-2 MoE (local, window 512), layer 3 MoE (global). **Synthetic weights** (`synth.py`, deterministic per
  128-row block; routed experts FP8 E4M3 with per-output-channel power-of-two scales, the converted format).
- Engine: `ErgoEngine` + `NeuronOps` v0, one process per NeuronCore, gloo for the step broadcast. Regions:
  attention (per prefill sequence / one per decode batch), FFN per layer, embed, head; in-graph all-reduce /
  all-gather. Layout `bringup8`: TP8 attention, EP8 experts (32 per core), dense / shared / lm_head TP8. MoE v0
  computes **every local expert densely** with routing-weight masks (no NKI kernel yet) — far from the real cost.
- Workload: the service scheduler on rank 0, prompts of 700 / 100 / 1300 tokens, 6 output tokens each, chunked
  prefill 1024 per step, ignore_eos.

## Correctness (j66, 8 cores, vs the CPU reference on the same weights)
`bringup ref` replays the device's StepBatches through `ErgoEngine + RefOps` (the reference agent's fp32 math via
`ErgoReference` over the synthetic weights) and compares the sampled tokens and the final hidden states.
Result (`docs/perf/data/engine_bringup_j66_compare.json`): **16 / 18 sampled tokens identical**; final-hidden
relative error **0.5-1.0 %** on 16 rows (bf16 matmul operands / KV vs the fp32 reference; the CPU eager run of the same
region code in fp32 matches the reference to < 1e-4, so this is the bf16 rounding). Two rows of decode steps 7-8
(rid 1 at position 103, rid 2 at 1301-1302) differ by 19-24 % and change the token; the next positions are back at
~0.6 %, i.e. transient per-token, not KV corruption: consistent with a near-tie in the router's top-8 (random
weights give small margins) flipping one expert under bf16 noise. The reference's router margins (gap between the
8th and 9th choice score, `docs/perf/data/engine_bringup_j66_router_margins.txt`) support it: the mismatching rows
have margins of 5e-4 - 1.3e-3 in MoE layers 1-2 (step 7 rid 1: 0.00054 / 0.00068; rid 2: 0.0012 - 0.0032; step 8
rid 2: 0.0013), where bf16 activations perturb sigmoid scores by ~1e-3; matching rows mostly have larger margins.
With the real weights the agreement check must therefore use the tiered teacher-forced tolerance, not bitwise
tokens.

History: j32 (4 cores) disagreed (hidden rel err ~1): padded key positions were `1 << 40`, which the device holds as
int32 (-> 0), so padded keys became visible. With `1 << 30` (commit 3a85f48) the device matches.

## Per-region timing (j66, 8 cores = 2 chips, synced per region; medians of 5)

| step | rows | step ms (unsynced) | region (ms each x per step) |
|---|---|---|---|
| prefill (3 seqs, 1024 rows) | 1024 | 235.5 | ffn_moe 60.6 x3, embed 13.8, ffn_dense 3.8, attn_local_pre 1.4 x9, attn_global_pre 1.6 x3, head 2.7 |
| decode (1 row) | 1 | 44.0 | ffn_moe 12.3 x3, attn_local_dec 1.24 x3, attn_global_dec 1.8, ffn_dense 1.0, embed 1.9, head 2.4 |

j32 (4 cores, TP4/EP4, 64 experts per core): prefill 420 ms (ffn_moe 119 x3), decode 79.6 ms (ffn_moe 23.0 x3).

Reading for the simulator: these are **v0 torch regions**, not the kernels. The per-launch floor of a small region is
~1.0-1.3 ms here (attention decode for one row, dense FFN for one row), i.e. compiled-region launch + in-graph
collective overhead dominates small steps; the dense-over-local-experts MoE scales with experts per core (EP4 23 ms
vs EP8 12.3 ms per decode layer) as weight streaming (2 GiB of FP8 per core per layer at EP8 -> ~6 GB/s effective,
dequant to bf16 in-graph). The NKI expert kernel and attention kernels replace these regions next; the
region-structure costs (launch floor, collectives) carry over.

## After the driver reset (j76, 8 cores, 2026-12-03)
- **Semantics probe** (`ergo/neuron/tests/device_probe_semantics.py`): bf16 matmul -> fp32, fp32 RMSNorm, in-graph
  `index_copy_` on inputs (KV / output buffers), topk, masked softmax with int64 positions, in-graph all-reduce,
  FP8 -> bf16 dequant, dict arguments: all equal to CPU (matmuls 1.6e-3 = bf16 accumulate order).
- **Per-layer region check** (`device_check_ops --small`, same inputs on device and CPU eager, bf16 both): attention
  output 0.2-0.5 %, K pool 0.28 %, layer output 0.3 % (decode) / 1.8-2.3 % (prefill MoE layers), tokens identical
  (`docs/perf/data/engine_bringup_j76_region_check_small.jsonl`).
- Bring-up at world 8 reproduced j66 (same tokens), timing within 2 %: prefill 240 ms, decode 43.4 ms
  (`engine_bringup_j76_timing.json`).

## Per-core HBM reserve (j76, driver categories, `engine_bringup_j76_hbm_rank0.json`)

| category (GiB per logical core) | after load | after the run |
|---|---|---|
| tensors (weights 7.40 + KV 0.016 + activations / index buffers) | 5.40 (loading) | 7.78 |
| model_shared_scratchpad (largest region's scratch) | 0 | **1.00** |
| model_code (NEFFs) | 0.004 | 0.109 |
| collectives buffers | 0 | 0.083 |
| dma_rings | 0 | 0.045 |
| runtime + constants | 0.008 | 0.031 |
| **total** | 5.41 | **9.05** |

**Reserve beyond weights + KV = 1.63 GiB/core** in v0: the shared scratchpad (1.0 GiB, sized by the biggest region:
the v0 MoE region densely over 32 experts x 1024 rows), activation/index tensors (0.36 GiB, mostly the fp32
residual / attention-output buffers at 1024 rows and the step's index tensors), NEFF code 0.11, collectives 0.08,
DMA rings 0.05. ("peak" reads 18.6 GiB in both categories' sum — a driver high-water mark that includes the weight
load staging; to be understood before relying on it.) Levers toward the sim's <= 1 GB target: the NKI expert kernel
(tiles instead of [rows, 4096] fp32 intermediates) shrinks the scratchpad; bf16 residual buffers and smaller prefill
row buckets cut activations; fewer distinct NEFFs cut model_code. To be re-measured with the kernels and at world 64.

## NKI MoE path in the engine (j88 / j93 / j114, open)
- `moe_impl=nki` / `nki_decode` (runtime options of the loaded engine, compared in one job by `bringup --sweep`).
- j88: the NKI router kernel takes T <= 128 rows (prefill rows 1024 failed at trace) -> torch router above 128 rows;
  the moe agent then reported the router kernel fails on repeated in-region calls -> torch router everywhere for now.
- j93: the option-A prefill region (prefill kernel + all-to-all + owner sum, host tables) compiled for > 60 min
  without finishing (cancelled): compile time of that region is a risk to resolve with the moe agent.
- j114: decode as ONE region (torch router + `moe.ep_tables_dev` + `moe_device.moe_decode_ep` (q-blocked down
  layout) + shared expert + one all-reduce) traced and compiled, then failed at run time on every rank with
  "scatter/gather (indirect memory copy via vector DGE) out-of-bound access" (neff instruction 80) and hung
  (cancelled). The torch-MoE sweep config of the same job reproduced the functional run exactly (18/18, 0.0).
  Inputs at the failure: 8-row bucket (1-3 live rows, padded rows routed with weight 0), EP8 (32 local experts per
  core), RC = min(128, 8 T) = 64. Handed to the moe agent (likely the device table builder or the kernel's indirect
  DMA with padded / repeated rows).

## Full 64-layer engine on the real checkpoint (j143, 2026-12-03)
- **First end-to-end run of the whole model.** Layout `v1lite-c32` on all 64 cores: attention TP16 x 4 DP groups,
  KV head replicated over each TP pair, no CP. Experts EP64 (4 whole experts per core) with the torch MoE region.
  Dense layer 0, shared expert, embedding and LM head over all 64 ranks. MoE / dense / embedding / head rows are
  all-gathered over the DP groups and reduced back (reduce-scatter over the world, all-gather over the group's
  TP16).
- Weights: the real `fp8-row-kn` checkpoint through `shards-v1-c32`, loaded 4 layers at a time per rank, ~97 s.
- Three chat prompts through the Ergo chat template, 24 greedy tokens each, `ignore_eos`
  (`docs/perf/data/engine_64l_j143_outputs.json`):
  - "What is the capital of France? Answer in one word." ->
    `I'll respond with one word: Paris. I'll respond with just Paris.<ctrl2>Paris<ctrl100><eos>...` (correct answer,
    correct reasoning / answer / end-of-turn structure)
  - fib: `I'll respond to the user's request to complete the Python function fib(n). I should decide on the`
  - German: `I'll respond with a simple translation. I'll translate "The weather is nice today." into German: "`
- Numerics, 4-layer prefix of the same real weights on the same layout (j131), vs the CPU MXFP4 reference:
  17 / 18 tokens identical, hidden error 0.14-0.25 %. The one mismatch (11 %) is a single transient token, the
  router-near-tie pattern seen before.
- Timing: per-layer regions, synced per region, `docs/perf/data/engine_64l_j143_timing.json`.
  - **Decode step (3 rows): 920 ms.**
    - per region: local attention 1.18 ms x 48, global attention 1.15 ms x 16, MoE 3.07 ms x 63, dense 2.2 ms
    - embed: **137 ms**. It is its own region with world collectives; fold it into the first block.
    - head: 1.05 ms
  - **Prefill step (188 rows): 1.04 s.** MoE 19.1 ms x 63, local attention 5.7 ms x 48, embed 229 ms.
  - The ~128 region launches per step and the launch throttle dominate: the 63-entry device queue needs a wait on
    the launch 24 back.
- Per-core HBM (64 layers): total 19.45 GiB = weights 18.22 + KV 0.25 + **reserve 0.98 GiB**. Reserve breakdown:
  shared scratchpad 0.5 GiB, collectives 0.23, NEFF code 0.21, DMA rings 0.06.
- **16-layer block regions (option `block=16`) are not yet correct on device.** In the same job, decode was ~350 ms
  per step, but tokens matched the per-layer run for only the first 4 tokens and then diverged (39 / 72).
  - On CPU, the block graph compiled with `aot_eager` (functionalized) matches the per-layer engine exactly.
  - So the suspect is how the lite backend writes back many mutated inputs (16 layers of KV pools + the attention
    output buffer) in one graph. Device probe j146 tests this.

## Block regions and NKI MoE, replayed on the run's own batches (j147, 16-layer real prefix, 64 cores, v1lite-c32)
The sweep now replays the functional run's batches with every engine-only config (the same fed tokens), so
tokens and hidden states compare step by step (`docs/perf/data/engine_16l_j147_sweep.json`):

| config | tokens vs per-layer torch | max hidden error | decode step (unsynced) |
|---|---|---|---|
| `block=16` (16 layers per region, torch MoE) | 32 / 36 | 17 % | 200-270 ms (first call compiles: 177 s prefill + 226 s decode) |
| `moe_impl=nki_decode` (one-region NKI EP decode, per-layer regions) | 33 / 36 | 13 % | ~270 ms (first decode compile 10.5 s) |

The fed tokens are identical, so the few large hidden errors are single routing flips at router near-ties under
bf16. The same pattern appears for the per-layer engine vs the CPU reference (one 11 % row in j131). Both
configs are therefore correct within the relaxed tolerance; a per-row histogram is still needed to show that no
other error source hides behind the max.

- The j144 out-of-bound access is fixed: padded rows now spread over the experts instead of all routing to one
  top-8.
- `moe_impl=nki` (option-A prefill region with host tables) was still compiling after 23 min and was cancelled.
  The moe agent compiles the bare region in 2.6-7 s, so something in my composition (DP gather, shared expert, 64
  ranks) makes the graph expensive. Open.
- Per-layer torch at 16 layers, synced per region: decode 416 ms (embed 148 ms!), prefill 544 ms.

## AgentX task gates on device (service `--profile C32`, `v1lite-c32`, real weights; j150-j162)
- Smoke (j150): chat answer "Paris" with reasoning / content split, prefix reuse (cached_tokens 1280 of 1374),
  `POST /admin/reset` fresh (cached_tokens 0, active_requests 0). Fixed on the way: prefix hashes for prompts of
  exactly k * 128 tokens.
- Teacher-forced gate `tf` (prefill path, task @ 3640bbb / e4129b9): **PASS** - tier A 0 / 535 flips, tier B 2 / 114
  (budget 10), tier C 9-14 / 62.
- Decode-path gate `fr` (task @ e4129b9): per-layer and `block=16` both report the same single "tier-A flip" at
  `oracle/reason_train` step 219 (margin 18.96), deterministic. It holds with the prefix cache off, with the record
  run alone, and wherever the request restarts. B flips are 2-3 (budget 10).
  **This is not an engine error.** At step 218 the FP32 oracle's top-2 are ' ' (251316, 55.76) and ' \\'
  (697, 55.16), margin 0.59 (tier C). The engine's decode picks ' \\'. `fr_record` matches by text prefix, so " \boxed…"
  passes the step-218 check (it starts with " ") and the mismatch is charged to step 219.
- Teacher-forced decode probe (j162: the same row computed by 3 decode steps fed the oracle tokens vs by prefill):
  - decode predicts the oracle's '8' at 219
  - the residual-stream difference is 0.02-0.09 % through layer 9
  - MoE routing near-ties then add jumps at layers 10 (3.3 %) and 20 (5.9 %), with attention outputs differing by
    only 0.2-0.3 %; final 1.6 %
- `moe_impl=nki_decode` cannot run on the full model: kernel-layout experts plus the torch copies for prefill do not
  fit in HBM (j156 OOM). `moe_impl=nki` frees the torch copies. It is a start-up option (`engine_options` /
  `ERGO_ENGINE_OPTIONS`) and depends on the NKI option-A prefill path.

## C32 seed (v1cp-c32 CP4, block=16 decode, torch MoE) through the service (j169, task dd553da)
- **Gates PASS.** `fr` (decode path, per token): tier A 0 / 550, B 2 / 116, C 15 / 63 (683 decode-produced steps).
  `tf` (prefill path): A 0 / 550, B 3 / 116, C 9 / 63.
- Smoke: "Paris"; prefix reuse 1280 of 1374 prompt tokens cached; `/admin/reset` fresh; ready in 300 s.
- AgentX harness (offline corpus, C 1, 2 traces, 120 s, `--unsafe-override`):
  - warm-up: 11 / 11 requests, 0 errors, 0 overflows
  - cold ~315k-token first turns: TTFT 608 s and 614 s (~520 prefill tokens/s)
  - follow-up turns reusing the prefix: TTFT 2.4-13.3 s
  - the 150 s profiling window ended with its single (long) request in flight, so no records
- **Blocker for a measurement: cold prefill throughput.** Each lane's warm-up starts with a cold prompt of a few
  hundred thousand tokens; at ~520 tokens/s, C32's warm-up alone would take hours.
  - Prefill causes: per-layer prefill regions, the torch MoE over gathered rows (NKI option A is ~5x faster), CP
    prefill chunking.
  - Evidence: `docs/perf/data/service_c32_j169_*`.

## Seed prefill speed: breakdown, sequence-parallel prefill, block prefill (j186 / j196, v1cp-c32, real weights)

`ergo/neuron/engine/prefill_bench.py`, one full-model load, torch MoE, chunk 1024 per DP group; tok/s steady
(2nd pass: the bench has no warm-up, the 1st pass compiles the context buckets). Raw: `prefill_bench.json` of j196.

| | tok/s | step | first token | HBM max |
|---|---|---|---|---|
| cold 64k, seed (per-layer, 1 of 4 groups busy) | 326 | TTFT 200.9 s | 248 | 22.2 GiB |
| cold 64k, **SP** (one request split over the 4 groups) | **1285** | TTFT 50.7 s | 248 | 21.7 GiB |
| 300k prior, seed, 1024 rows | 323 | 3.17 s | | 21.6 GiB |
| 300k prior, **SP**, 4 x 1024 rows | **1147** | 3.57 s | | 21.6 GiB |
| 300k prior, block_prefill=4 | 24 | 42.2 s | | 23.3 GiB |
| block_prefill=16 (j186) | does not load: `Allocation Failure` | | | ~22.7 of 24 GiB used |

Per-region synced breakdown of one step at the 300k prior (median ms x calls; the wall minus the synced sum is launch /
host time, ~4.5 ms per region launch):

| region | seed (1024 rows) | SP (4096 rows) |
|---|---|---|
| ffn_moe (torch, 63 layers) | 26.4 x 63 = 1669 | 27.5 x 63 = 1741 |
| cp_pre_out (CP all-to-all + merge + o-proj; absorbs the groups' skew) | 19.4 x 16 = 344 | 17.5 x 16 = 317 |
| cp_pre_chunk | 1.87 x 48 = 140 | 1.76 x 192 = 381 |
| attn_local_pre | 2.67 x 48 = 127 | 2.86 x 48 = 141 |
| cp_pre_qkv / embed / dense / head | 26 / 32 / 5 / 1 | 28 / 9 / 5 / 1 |
| synced sum / wall | 2344 / 3169 (194 launches) | 2623 / 3571 (338 launches) |
| priors 0 / 100k (seed) | 3025 / 3098 ms per step | |

- SP: the MoE (gathered rows padded to 4 x 1024 either way) costs the same for 4x the real rows -> 3.9x cold (same
  first token after 64k), 3.55x at the 300k prior (the CP chunk regions grow with 4 query blocks).
- Multi-layer prefill regions on torch MoE are a dead end: 16 layers do not fit the HBM left (~1.3 GiB); 4 layers
  load but run 2.6 s per region (vs ~4 x 30 ms per layer).
- Device noise floor between graph variants of the same math at the 300k prior: hidden rel. error 0.056 (block4 vs
  per-layer) and 0.065 (SP vs per-layer). Prefill variants are accepted on tokens (first token of a cold prompt, then
  the task's tf / fr gates), not on a hidden tolerance (`tools/pick_prefill.py`).
- Remaining cost of an SP step: torch MoE ~70 %, launches ~25 %: the NKI prefill MoE (moe_prefill=nki2, one region
  per layer, block regions once the torch experts are freed) is the next lever.

## C1 decode block: op accounting on CPU (scaffold, 2026-12-04; no device, no NTFF)

`tools/fxdump.py` traces the decode block regions of a small Ergo (H 2048, top-8, 8 gloo ranks tp 2 x dp 4, CP4
globals; block 16, rows-8 bucket, moe_decode=nki: the fused router + tables path) with the lite backend in CPU mode
and dumps each region's FX graph and StableHLO with source locations; `tools/hloacct.py` counts them per layer kind
and source line. Region g1 = 12 local + 4 global attention layers and 16 MoE layers. StableHLO is before neuronx-cc
fusion (elementwise chains fuse, reshapes are mostly free); collectives, NKI calls and materialized copies are what
costs.

| per layer (main 055f0ae) | FX ops | HLO ops | collectives (64 ranks) | NKI | matmul | compute | cast | layout | index |
|---|---|---|---|---|---|---|---|---|---|
| local (attn_body, torch) | 117 | 127 | 1: AR attn_tp | 0 | 4 | 35 | 11 | 65 | 10 |
| global (cp_decode_body) | 140 | 143 | 3: AG global_cp [q,k,v], A2A, AR attn_tp | 1 | 2 | 39 | 11 | 59 | 28 |
| MoE (moe_decode_kl_body) | 80 | 97 | 2: AG attn_dp, AR world (+ index_select) | 2 | 2 | 57 | 5 | 22 | 6 |

Per region 3,282 FX / 3,688 HLO ops, 36 NKI calls, 56 collectives at 64 ranks (+2 for the head). Per C1 step (4
regions): ~14.7k HLO ops, ~144 NKI calls, ~226 collectives. (The trace's 8 ranks take Coll.red's reduce-scatter +
all-gather; at 64 ranks 32 rows % 64 != 0 takes all-reduce + index_select.)

Avoidable ops, ranked by count per region (owners pick by expected device time, not count):

| # | item | HLO / region | owner | proposal / status |
|---|---|---|---|---|
| 1 | local attention torch path: einsum transposes (neuron_ops.py:146 / :162, 10 per layer), fp32 converts of the 512-key K/V window for all 8 rows (:137-138; 7 rows are padding at C1), interleaved-RoPE slices (:72-73), 3 RMSNorms, K/V scatters | -1,118 (local_attn=fused traced: 127 -> 26 per layer, +83 once per region; region 3,688 -> 2,570) | attn | `local_attn=fused` in the C1 profile after j318 + the fr subset |
| 2 | `_gate` recomputes sigmoid / softplus / exp / sqrt of the constant residual-gate weight (2 per MoE layer, 35 HLO per layer) | -269 (traced with `ERGO_GATE_PRE=1`: 35 -> 18 per layer, compute 26 -> 6; the rest are the a / b row slices and broadcasts) | scaffold (agreed with engine2 / moe) | `ERGO_GATE_PRE=1`: [2, H] coefficients at load (`neuron_ops.gate_coefs`), bit-exact on CPU, warm-up graph keys identical on all ranks; A/B cell in engine2's next C1 load |
| 3 | CP partial bookkeeping (global): page-chunk lse_combine after the kernel (20 per layer), `_scatter` + `index_select(ridx)` (~10), `_exchange` pack (5), `_merge` (29) | ~-250 | engine2 (+ attn kernel) | kernel combines its chunks and takes all Bt rows (lens 0), writes the packed [o, m, l]; engine2 backlog after j317 / j318 |
| 4 | 7 RMSNorms per layer (~10 HLO each: local 3, global `_qkv` 3, MoE 4) | ~1,100 (fusable, not removable) | attn / engine2 / moe | fusedn (input norm in the local kernel; not proposed yet: slightly more error, no device gain in j315); global `_qkv` could reuse the fused front end; MoE norm -> gate -> norm chain |
| 5 | ax_all: attention AR attn_tp + MoE AG attn_dp -> one world AR | -16 collectives (-63 per step) | engine2 | **parked**: engine2's in-region j288 (AR attn_tp 17 us, gather 50 us, world AR 64 us) puts it near break-even |
| 6 | MoE body copies: `local_rep` rebuilt per layer (moe_kl.py:130), `cat([h, zeros])` (:133), `_combine` converts + [T, 2H] cat (:53 / :57) + slices | ~-160 | moe | local_rep at load and no pad-row cat (x_pad=False) on moe's dev branch; the [T, 2H] cat stays (small at T <= 32) |
| 7 | global `_qkv` / cp_decode_body casts (qkv .float(), q scale -> bf16, k / v -> bf16, :446 / :467) + the QKV1 cat; `h @ wqkv.T` (cp_attn.py:365) | ~-40 | engine2 | bf16 where only the norms need fp32; input-major wqkv; backlog |
| 8 | in-graph weight transposes (`wqkv.T` neuron_ops.py:110, `sh_up_T.T` moe_kl.py:53) | ~32 | attn / moe | likely folded into dot_general; input-major storage removes the doubt |

Re-run after a change: `tools/fxdump.py OUT '<engine options JSON>'` (env as in its docstring), then
`python3 tools/hloacct.py OUT/g1.mlir` (or `OUT/graphs.json -g 1` for the FX graph).

## C32 AgentX runs: what one sample measures (scaffold, 2026-12-05)

- **j382** (v1cpsg-c32 BF16 2050 + sp_oldest + admit_skip_s 600 + admit_hit_first + host_pages 12288): the first
  valid C32 run. 256.4 tok/s/chip scored (84 requests, cache read 81 %); warm-up 6,579 s (354 one-token primers in
  barrier rounds); TTFT p50 18 s, ITL p50 446 ms (decode alternates 1:1 with prefill steps; decode is 79 % of a
  request's latency); a ~100 ms scheduler host gap before every step (admission scans; fixed in af970b5, 9x).
- **j383** (FP8 v1cpsg8-c32 3900, same knobs, before the host-gap fix): 101.9 tok/s/chip (32 requests, cache read
  45 %): its scored window opened with sessions whose previous turn had ended 2,000-3,600 s earlier (evicted), and FP8
  decode costs +55 ms per step (the KV write; attn's fix pending).
- **One C32 sample swings with which sessions enter the scored window.** The harness's warm-up timing decides which
  sessions are mid-trace when scoring starts, and their reuse distance decides hits. Replaying each run's own request
  sequence through the same scheduler (tools/replay_warmup.py, phases all): j382's sequence gives 65 of 73 scored
  follow-ups a cached prefix, j383's only 19 of 25 - the sequence alone moves the scored hit rate by ~15 points, and
  with it TTFT and tok/s/chip. Choose C32's sample count with that in mind (a faster or slower warm-up reshuffles the
  scored window).

**Follow-up migration (parked, scaffold 2026-12-05).** Moving a prefix-hit follow-up to a less loaded DP group looks
free under CP (its global pages are striped over every group; only the local window is group-local, and an lsync op
can copy it). A prototype (knob migrate_min_gap, window by lsync, global pages taken from the hit group's index) passed
an 8-rank CPU test, but the replay deadlocked: the prefix index is **per DP group** while CP's global pages are
**shared**. When the migrated request finishes prefill, its insert lands in the new group's index and creates
duplicate nodes for the prefix pages already indexed in the old group; those pages then hold two index references,
are never evictable (evictable = refcount 1) and pin capacity until nothing fits. A correct version needs a pool-wide
prefix index for the global pages under CP (with per-group window entries), or migration that moves the hit path's
nodes and window ownership to the new group. Replay gain where it ran was small (j382 sequence gap 2: steps 7,508 vs
7,160, scored hits equal; j383 sequence gap 4: 20 vs 16 hits), so it stays parked; sp_resume_min already puts idle
groups to work on follow-up prefill.
