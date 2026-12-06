# Real-checkpoint loading and compile / warm-up management

Owner: engine2. Code: `ergo/neuron/engine/weights.py`, `ergo/neuron/engine/warmup.py`; tests
`tests/test_engine_weights.py`, `tests/test_engine_warmup.py`. API: docs/INTERFACES.md "Engine weights and warm-up".

## 1. Real weights in the rank processes (j110, 2026-12-03)

**What ran:** the v0 truncated engine (`bringup device`): layers 0-3 of the **real checkpoint** (dense 0, MoE 1-2
local, MoE 3 global), 8 ranks with layout `bringup8` (TP8 attention, EP8 = 32 experts per core, dense / shared /
lm_head TP8). Weights came from `shards:/scratch/models/ergo/shards-bringup8:4`: pre-sharded by `tools/preshard.py
--layout bringup8` (24.6 s: 16 new pool files, 22.3 GB, the rest reused), read per rank with
`load_rank(names=layers 0-3 + head)`. Routed experts are FP8 from `fp8-row-kn`, which is bit-exact to MXFP4 for
layers 1-3. The workload was the bring-up one: prompts of 700 / 100 / 1300 random tokens, 6 output tokens each,
chunked prefill of 1024.

**Load:**
- Each rank read 7.39 GB (74 tensors) in **3.0-4.0 s**.
- The bit-exact check compared 87 tensors per rank on the device against the CPU shards (`verify_ops_weights`: wqkv,
  wo, every norm, router, shared, dense, 3 experts per layer with their scales, LM shard, final norm, embedding shard).
  It passed **on all 8 ranks** (`docs/perf/data/engine_realweights_j110_weights.json`).

**Numerics vs the CPU reference:** `bringup ref` replays the device's StepBatches through `ErgoEngine + RefOps` over
`ErgoReference(/scratch/models/ergo/mxfp4, layers=4)`, which is fp32 with exact MXFP4 experts
(`docs/perf/data/engine_realweights_j110_compare.json`).
- **17 / 18 sampled tokens are identical.** The final-hidden relative error is **0.17-0.53 %** on 16 rows; row
  (rid 1, pos 99, prefill) is at 1.7 %.
- One row differs: step 4, rid 0, pos 701. Its hidden error is 10.9 % and its token changed. The next positions of
  the same sequence are back at 0.2-0.4 %, so the error is transient and not KV corruption. The reference's router
  margin for that row is 1.9e-3 in layer 3 (the 8th vs 9th biased score), close to the ~1e-3 perturbation that
  bf16 activations put on sigmoid scores. That fits one expert flipping in the last layer. It is the same pattern j66
  showed on synthetic weights.
- This is in line with the synthetic-weights run (j66: 16 / 18 tokens, 0.5-1.0 %). The real weights add no new
  numerics issue at 4 layers.

**Step timing at the same shapes as j76 (synthetic):** prefill 234.7 ms, decode 48.8 ms. j76 measured 240 / 43.4 ms.
- The embed region is slower: 9.8 ms prefill vs 2.6 ms. The real embedding is F32 as published, so the vocab shard
  is 1 GiB F32 on the device in v0. The v1 design keeps it on the host (`HostEmbedding`).
- MoE 58.8 ms per layer (v0 dense-over-local-experts).

**HBM per core (j110 rank 0):**
- Weights 7.90 GiB: the 6.88 GiB of shards, the 1 GiB F32 embedding shard, and v0's [256, H] expert-norm tables. The
  v0 adapter places the rank's rows into a full table, 8 MiB per MoE layer; v1 ops reading the shard dict do not.
- Total after the run: 9.54 GiB. Reserve beyond weights + KV: 1.63 GiB, the same as j76.

**Full-model weight footprint per logical core:** largest rank, from each layout's `shards.json`, in GiB. 1 GiB =
1.074 GB.

| layout | attn | experts | shared + dense + router + norms + head | total |
|---|---|---|---|---|
| `c32-v0` (TP8, EP64) | 2.25 | 15.77 | 0.58 | **18.60** |
| `v1-c32` (TP16, EP64) | 1.25 | 15.77 | 0.58 | **17.60** |
| `v1-c1` (TP16, EP8 x ETP8) | 1.25 | 15.88 | 0.58 | **17.71** |

- j73 measured `tensors.peak` on c32-v0 within 0.65 MB of the plan.
- A logical core has 24 GiB. So v1-c32 leaves about **6.4 GiB** before activations, workspace and KV, or about
  **4.8 GiB** after v0's measured 1.63 GiB reserve.
- Keep the embedding on the host: on the device it would add 0.125 GiB per core at lm_tp 64 as F32.

## 2. Compile / warm-up of the v0 truncated engine (j115, j120, j128; real shards, layers 0-3, 8 ranks)

**Where a cold start's time goes.** In j110 the first steps took 90 / 73 / 74 s even though almost every NEFF was
already in the cache. The probe (`warmup.Probe`) breaks this down per graph. It wraps the toolchain's `_fw_compiler`
(lowering, plus the compile when the NEFF is missing) and `_executor_for` (NEFF load).

**Cold compile.** A new v0 attention graph costs **4.5-9.5 s** (lowering + neuronx-cc). This was measured serially
in j128 `cold_serial`, at the new ctx-16384 shapes.

**Precompile (phase A, j120).**
- Each of the 8 ranks traces its share of the 19 cases inside `native_precompile()`: 6-9 s per case, lowering only,
  with the compiles queued.
- All compiles were done about 80 s after engine-up. The serial equivalent is about 19 x 12-16 s.
- Phase B (lockstep load + run of all 19 cases) then took 45 s.

**Warm start (every NEFF cached), j128 `warm_fresh`:** 24 cases, 45 graphs per rank, **56 s**.
- Per graph: lowering 0.04-0.3 s, NEFF load 0.03-0.1 s.
- The MoE FFN graph is the exception: lowering 1.3-1.5 s, load 0.6-2.3 s, and about 4 s of dynamo / AOT trace,
  because v0 unrolls 32 local experts. MoE accounts for 17.5 s of the 56 s.
- So the NEFF cache works, and what remains is per-graph host work, proportional to the number of distinct graphs.

**Persistent `TORCHINDUCTOR_CACHE_DIR` (AOTAutograd cache on /cache): no benefit; leave it unset.**
- The Neuron backend was still called for all 45 graphs, so the AOT cache never hit.
- The run with it (`warm_persist`) took 522 s, with 430 s inside `_fw_compiler`. That number is confounded: j127 was
  compiling a 64-layer graph on the same host at the time (CPU contention). Even so, nothing points to a gain.

**Bugs found:**
- `torch.distributed.barrier()` raises on Neuron lite (PrivateUse1 hooks; j115). Use a gloo `all_reduce` of a CPU
  tensor instead.
- `NeuronOps.reset()` (`K.zero_()`) raises "Can't call ReserveSpace on shared storage" on device (j120). This affects
  the service's `/admin/reset` on device. warmup.py falls back to copying zeros.

**Shape-count explosion in v0.** v0 pads global keys to multiples of 512, so every 512 tokens of context is a new
attention graph. `plan()` reports full coverage at max_context 1M (decode B 1/8/64, chunks 128-4096) as 16,373
distinct cases, versus 90 for the geometric subset. At ~5-7 s per compile and ~0.3 s per warm graph per rank, that is
unworkable. The v1 kernels must keep power-of-two context buckets.

## 3. Compile time vs layers per decode region (j127, lead request)

**Setup:** `ergo/neuron/bench/bench_region_layers.py`, rows in `docs/perf/data/engine_region_layers_j127.jsonl`.
- One decode layer at the v1-c32 per-rank shapes, built from v0-style torch ops: TP16 attention (4 Q + 1 KV head),
  1024 KV slots with an in-place write, o-proj + world all-reduce, router, 2 FP8 experts dequantized in-graph, a
  shared-expert slice, a second all-reduce, and the residual gates.
- 4 ranks (one chip), B 8. Each region was a cold compile (salted input). A 64-layer step = 64/L calls of the block.

| layers per region L | lowering + compile (s) | per layer (s) | NEFF load (s) | graphs for a 64-layer step | step (ms, 64 layers) |
|---|---|---|---|---|---|
| 1 | 10.3 | 10.3 | 0.06 | 1 | 69.8 |
| 4 | 31.2 | 7.8 | 0.18 | 1 | 65.7 |
| 16 | 125.3 | 7.8 | 0.91 | 1 | 66.8 |
| 64 | **690.9** | 10.8 | 3.44 | 1 | 68.3 |

**Findings:**
- Compile time is about linear in the layers per region (7.8-10.8 s per layer), and slightly superlinear at 64. A
  whole-step decode region is about **11.5 min** per graph (per decode batch bucket x context bucket) for these
  torch-op layers. NKI-kernel layers will differ, so re-measure.
- **Identical blocks share one NEFF.** Calling the L-layer block on the other weight slices compiles nothing:
  1 graph in total, 0.05 s for the remaining blocks. Weights are graph inputs, so the cache key is shapes only.
- With Ergo's period-4 pattern (local, local, local, global after layer 0), blocks of 4 or 16 layers give one NEFF for
  layers 4-63, plus a variant for the first block (dense layer 0).
- **An in-graph loop is not available.** `torch._higher_order_ops.scan` fails to lower: "Higher-order operation
  'scan' not implemented in the FxImporter". So block-level reuse = one compiled block called 64/L times per step.
- Launch cost in this test is small: going from 64 launches (L 1) to 16 (L 4) saved 4.1 ms, about 85 us per launch.
  Launches were pipelined with no host sync between blocks, and each block's in-graph v0 MoE dequant dominates the
  step. Fusion gains above L 4 were within noise here; the attn agent's 9-40 ms fixed cost per region was measured on
  another path.

**Recommendation:**
- Compile **4-layer (or 8 / 16) blocks and call one NEFF 16 times per step**, not a 64-layer region. Compile time
  stays bounded (about 30 s per bucket at L 4, about 2 min at L 16, against 11.5 min at L 64) and is paid once for all
  blocks.
- Choose L by the measured launch overhead of the v1 regions. If their fixed cost really is ms-scale, L 16 is about
  2 min per bucket.
- Keep the bucket set small:
  - decode batch buckets, per the sim's `dbuckets` [16, 32] for C32;
  - prefill chunk 1024-2048 per group for C32 and 512 for C1 (DESIGN v1);
  - global-attention context buckets as power-of-two multiples of 16384, 7 buckets up to 1M.
  A whole-step region x (2 decode buckets x 7 context buckets) = 14 graphs x 11.5 min. In parallel that is about
  12 min of wall time if the host can run 14 neuronx-cc processes; serially it is 2.7 h.
- Precompile once per layout and keep the cache keys stable. The cache is per vibesys task: see below.

**Compile cache scope:**
- In jobs, `/cache` = `~/.cache/vibesys-cli/<task>-<image hash>/` on the host, one directory per task (`ergo-bringup`
  and `ergo-agentx-uc-c32` are separate). NEFFs compiled under ergo-bringup are **not** visible to AgentX
  measurement jobs, so their first run compiles cold.
- Run the warm-up (`python -m ergo.neuron.engine.warmup device ...` with the serving layout, or
  `NeuronRunner.warmup`) once under the measurement task before measuring, or make the service run it before it
  reports ready (worker.py already calls `runner.warmup`).

## 4. Context parallelism of the global layers (CP4 over the DP groups; j153 / j157 / j159)

**What it is.** Preset `v1cp-c32` is v1lite-c32 plus `global_cp_over_dp`. A sequence's global pages are striped over the
4 DP groups' pools (page j on group j % 4), so one request can hold up to 4 x a group's pool. The per-layer data flow
and the scheduler's page ownership are described in INTERFACES "Context parallelism of the global layers".

**CPU checks.** `ergo/neuron/tests/test_neuron_ops_dp_cpu.py` (CP cases, 8 gloo ranks, tp 2 x dp 4) matches RefOps
token for token, per layer and in 4-layer blocks. It covers:
- requests longer than one stripe (up to 9000 tokens over 31-page stripes);
- prefix hits;
- a second wave whose prefixes are filled back from the host tier onto their stripes.

The debug replay also showed the final hidden states within 1e-4 of RefOps. It found a latent bug: `run_ops` spilled
`.cpu()` views on CPU, which later fills overwrote. The spill now copies.

**Device, truncated real model (j153 trunc, j159 trunc).** Layers 0-3 of the real checkpoint (`shards-v1-c32:4`),
64 ranks, 48 global pages per stripe (6k tokens). Requests of 15000 / 3000 / 700 tokens, 4 greedy tokens each; the
15k one spans all 4 stripes.
- Against the CPU MXFP4 reference (`cp_check ref`): **12/12 tokens identical**. The 15k request's final hidden states
  are within **0.14-0.30 %** (`docs/perf/data/engine_cp4_j153_trunc_compare.json`).
- j159 repeats the run with the prefill split into 4-page chunks (`ERGO_CP_FLAT_PAGES=4`) and gives the same tokens.

**Device, full 64-layer real model: needle beyond the v1-lite cap (j159).**
- Setup: one 313,598-token chat prompt with "The secret code of Cobalt-682 is 2058756." at 12 % depth, 16 greedy
  tokens. Pools per rank: 1536 global (x 4 stripes = 786k tokens per request), 128 local.
- **The answer was "2058756"**, followed by end-of-turn (`docs/perf/data/engine_cp4_j159_needle.json`).
- Prefill took about 2.0 s per 1024-token step (307 steps, ~10.5 min). Decode at 313k context took 0.28-0.30 s per
  token on the v1-lite torch path (per-layer regions, torch MoE), not tuned.
- HBM per core during the run: 21.6-22.0 GiB in total.

**Failures on the way (fixed):**
- j153: the prefill graph for a 1024-local-page bucket could not load at about 256k context ("Allocation Failure" in
  `create_data_refill_rings`).
- j157: the same failure with that graph split into four 256-page kernel calls. At that point the core used
  23.75 GiB, with DMA rings at 0.62 GiB and growing with each new bucket graph.
- Fix: CP prefill is now three kinds of regions: qkv + all-gather + owner write, then one fixed-shape **chunk region of
  <= 256 local pages** called once per chunk (no collectives, so ranks may run different counts), then
  all-to-all + merge + o-proj. The NEFF count no longer grows with the context, and DMA rings stayed at 0.03-0.11 GiB
  up to 313k tokens.

**Open:**
- `kv_split`: the pair still replicates its head; 8 stripes would double capacity.
- Decode at ~1M context: the decode_gather graph grows per power-of-two page bucket. It needs the same fixed-chunk
  treatment if HBM gets tight.
- The ~900k needle needs `global_pages` >= 1800 per rank. The C32 profile's 2048 plus local 256 put HBM at 23.75 GiB
  in j157, so the pool sizes need care.
- CP has not been tried in block-16 decode regions or with the NKI MoE on device.

## 5. The AgentX task's long answer checks through the service (CP4; j163 / j165 / j170 / j172)

**How they were run.** `tools/long_checks.py` launches `python -m ergo.service --profile C32` (64 ranks, real
weights, warm-up of 29 cases). It then sends the task's answer-checked cases (evaluator @ e4129b9, `answers.py` /
`checks.answer_verdict`, read-only copy in the job commit) as `/v1/completions`: the 6-digit code must appear in the
reply, with no other code of its session. Profile defaults: torch MoE, decode in 16-layer block regions. All
evidence is in `docs/perf/data/engine_cp4_long_checks.json`.

| case | prompt tokens | reply | TTFT | cached | job (pools per rank) |
|---|---|---|---|---|---|
| m64k_t1, per-layer regions | 64,098 | 840169 | 132 s | 0 | j163 (1800 / 128) |
| m64k_t1, block-16 decode regions | 64,098 | 840169 | 122 s | 0 | j163 |
| v400k_t1 (cold) | 400,065 | 652114 | 794 s | 0 | j165 (1800 / 128) |
| v400k_t2 (follow-up turn) | 402,443 | 726549 | **14.9 s (0.019 x cold, limit 0.5)** | 400,000 | j165 |
| v900k_needle | 899,887 | 474730 | 1731 s | 0 | j165 |
| v900k_passkey | 900,125 | 630363 | 1784 s | 0 | j165 |
| m64k_t1 (C1 profile) | 64,098 | 840169 | 141 s | 0 | j170 C1 (2050 / 64) |
| m64k_t1 | 64,098 | 840169 | - | 0 | j172 (2050 / 128) |
| v900k_needle | 899,887 | 474730 | 1747 s | 0 | j172 |
| **synthetic 1M needle** (cp_check.needle_prompt, depth 50 %) | **1,040,070** | 7624039 | 2041 s | 0 | j172 |

All cases passed.

**Capacity.** C32 and C1 now use `v1cp-c32` with 2050 global pages per rank. That is 4 stripes x 2049 pages =
1,049,088 tokens per request, so a full `max_context` = 1,048,576 request (prompt + output) fits and the frontend's
KV-capacity 400 never triggers below it.

**HBM.** Core 0 after the 1.04M request: **22.53 GiB** of 24 (tensors 20.70, NEFF code 0.34, shared scratchpad 1.06,
DMA rings 0.14). After the 64k case it was 22.14 GiB.

**Prefill rate.** About 2.0 s per 1024 tokens at short context, rising to ~2.3 s near 1M. TTFT at 1M is 34 min (torch
MoE prefill, not tuned).

**Start-up notes:**
- j170's C32 launch died once in warm-up with "posix_spawn failed: Bad address" (compiler process start); the next
  launch in the same job was fine, so long_checks now retries a failed start-up once.
- `moe_impl=nki_decode` cannot be switched on at runtime on the full model (OOM, j163; known j156).
- `moe_impl=nki` at start-up failed in warm-up in j165: the moe agent traced it to the prefill item tables
  overflowing on warm-up's repeated token, fixed in 5147984.
- j172: a second launch with `block=16;moe_impl=nki` on main, which includes the 5147984 fix.
  - Warm-up case 1 (decode) passed in 90 s.
  - Case 2 (prefill-B1-n128-ctx512, the NKI option-A prefill) then **hung**: no log for 25 min, every rank at 100 %
    CPU, the last log lines being the in-graph all_to_all setup.
  - The job was cancelled to free the node. CP with the NKI MoE stays unverified. Logs:
    `~/ergo-work/engine2/j172/nki/`.

## 6. KV split across the TP16 pair (8 global stripes; CPU-proven, device items pending)

**What it is.** Preset `v1cps-c32` is v1cp-c32 plus `kv_split`. The pair sharing a KV head now holds alternate
stripes of its global pages instead of a copy each. Data flow: INTERFACES "Context parallelism of the global layers".

**CPU proof.** `ergo/neuron/tests/test_neuron_ops_dp_cpu.py` at TP16 x DP2 (32 gloo ranks; tiny model with 16 Q /
8 KV heads):

| case | stripes | result |
|---|---|---|
| CP only | 2 | matches RefOps token for token |
| CP + KV split, per-layer regions | 4 | matches RefOps token for token |
| CP + KV split, 4-layer blocks | 4 | matches RefOps token for token |

The workloads include requests longer than the per-stripe pool, prefix hits, and host-tier spill / fill. The CP
cases at TP2 x DP4 still pass.

**HBM per core.**
- A global page costs 1 MiB per rank across the 16 global layers (128 tokens x 128 x 2 (K, V) x 2 B x 16 layers).
- v1cp-c32 needs 2050 pages per rank for one 1,048,576-token request, i.e. 2.0 GiB. With the split, the same
  capacity needs 1026 pages: **1.0 GiB freed per core**. The alternative is to keep 2050 pages and double the global
  KV the node holds resident: 2.1M tokens instead of 1.05M. That halves the host-tier traffic for C32's ~7M tokens of
  live sessions (32 x mean 219k).
- Measured context (j172, v1cp at 2050 / 128): 22.53 GiB of 24 used, of which 20.70 GiB is tensors.

**Decode.**
- Each rank's `decode_gather` reads half the KV bytes (H 8 over ctx/8 instead of H 4 over ctx/4).
- Added per global layer: two small pair all-gathers on adjacent cores (q: n x 4 x 128; partials: 4 x n x 8 x 130 x
  fp32 = 33 KB x n).
- The attn agent's j178 measures both at B 32 / 128 rows and ctx 64k / 256k / 1M. Their expectation: about 2x on the
  kernel at 256k-1M, small at 64k (the 128-page fold granularity).

**Measured decode kernel time** (attn agent, j178, one core, `decode_gather`).
- Columns: Bt = gathered query rows; "today" = H 4 over ctx/4 keys per rank, "split" = H 8 over ctx/8. Rows:
  `docs/perf/data/engine_kvsplit_j178.json`.

| global ctx | Bt 32 today | Bt 32 split | gain | Bt 128 today | Bt 128 split | gain |
|---|---|---|---|---|---|---|
| 64k | 0.515 ms | 0.541 ms | 0.95x | 1.86 ms | 2.23 ms | 0.83x |
| 256k | 1.745 ms | 0.922 ms | **1.89x** | 8.07 ms | 4.17 ms | **1.94x** |
| 1M | 7.81 ms | 3.66 ms | **2.13x** | 35.9 ms | 17.5 ms | **2.05x** |

- Pair all-gather (adjacent cores, slope method): 7.3-8.2 us at 4-130 KB, 20 us at 1 MB. The two per layer add about
  16 us.
- Per decode step (16 global layers): about **-66 ms at 1M** and **-13 ms at 256k** (Bt 32), and **+0.4 to +6 ms at
  <= 64k**. Short contexts lose because the 128-page fold granularity leaves the half stripe's compute unchanged.
  AgentX's mean context is ~219k, so the split pays off overall.
- A per-bucket choice is not possible: the stripe layout is fixed per deployment.

**Device items for scaffold's next batched load** (no full load of my own):
1. Truncated real model on v1cps-c32 vs the CPU reference:
   `python -m ergo.neuron.engine.cp_check device --layout v1cps-c32 --weights
   shards:/scratch/models/ergo/shards-v1-c32:4 --global-pages 48 --local-pages 64 --out $A/kvs`, then
   `cp_check ref --run $A/kvs/run.pkl` on the host. Expect 12/12 tokens and the hidden errors of j153.
2. In the full-model service launch: `ERGO_PROFILE_OVERRIDES="layout=v1cps-c32,global_pages=1026"`, then
   `tools/long_checks.py --configs "[{}]" --cases v900k_needle`. That gives m64k_t1 + the 900k needle + HBM per case.
   Compare the decode step time with v1cp at the same batch.


### 6b. Gated split and real-row attention (CPU-proven; device items pending)

**Gated split (lead, after j178).** A sequence's first `kv_split_from` tokens stay replicated in the pair. That
part keeps today's H 4 over ctx/4 attention, so short contexts pay nothing extra. The tail beyond is split (H 8 over
ctx/8, the 2x region).
- The pair collectives run only in steps where some row reaches a split page.
- Preset `v1cpsg-c32`: split from 256k; 1281 replicated + 768 split pages per rank at the C32 pool of 2050 pages.
  - One request still reaches 1,048,576 tokens: 2048 replicated + 6144 split pages.
  - The node holds 4 x 1281 + 8 x 768 = 11,268 pages = **1.44M tokens of global KV** (v1cp: 1.05M, +37 %) in the
    same HBM.
- CPU: TP16 x DP2 cases `kvsg` (split from 2048 tokens, 15 replicated pages per rank; per-layer regions and 4-layer
  blocks) match RefOps token for token, with requests mixing replicated and split pages, prefix hits, and host-tier
  spill / fill.
- `tests/test_cp_attn_index.py` checks that over the 8 ranks every position is held twice in the replicated part and
  once in the split part.

**Attend only the real rows (C1).** The CP all-gather gives cp x B rows, but rows without keys in a part (C1: 3 of
4) are dropped before the kernel (`ridx`, power-of-two padded) and scattered back with l = 0. Lead's prediction:
0.90 -> ~0.25 ms per global layer at 1M, about -10 ms per C1 token. CPU tokens are unchanged against RefOps.

**Device items for scaffold's batched load (in addition to section 6):**
- Truncated check: `cp_check device --layout v1cpsg-c32-t --global-pages 48 ...` (gate at 4096 tokens, 24
  replicated pages per rank, so the 15k request crosses it), then `cp_check ref`.
- In the full service launch: `ERGO_PROFILE_OVERRIDES="layout=v1cpsg-c32"` with m64k_t1 + v900k_needle (the
  needle's tail is split) + C1 decode step timing at 1M.

## 7. Per-core HBM: what the 20.70 GiB of tensors are, what was reclaimed, pools at the edge (CPU-side)

**How it was measured.** `tools/hbm_budget.py` builds rank 0's `NeuronOps` on the CPU exactly as a device rank
does: real shards, the layout, the profile's pools. It sums every tensor by unique storage and category.
Rows: `docs/perf/data/hbm_budget_*.json`.

**v1cp-c32 at 2050 global / 128 local pages, before the fix: 20.59 GiB of tensors.** j172 measured 20.70 on device;
the 0.11 GiB difference is per-step buffers (a_out, index tensors, in-flight outputs).

| item | GiB per core |
|---|---|
| routed experts (4 x FP8 64 MiB x 63 layers + scales + the rank's 4 expert-norm rows) | 15.76 |
| attention (wqkv + wo, 64 layers, TP16) | 1.25 |
| router gate (bf16 [8192, 256] x 63, replicated) | 0.25 |
| shared expert slices | 0.25 |
| embedding vocab shard (F32) | 0.125 |
| LM-head shard | 0.06 |
| dense layer 0 + norms | 0.03 |
| **weights total** | **17.72** |
| **full [256, 8192] expert-norm tables** | **0.49** (reclaimable) |
| KV: global 2050 pages x 1 MiB | 2.00 |
| KV: local 128 pages x 3 MiB | 0.375 |

**Reclaimed: the 0.49 GiB expert-norm tables.**
- The weight adapter served a full [256, H] table per MoE layer, NeuronOps put it on the device, and the rank kept a
  4-row view of it, so the whole table stayed alive. NeuronOps now keeps a clone of its rows and drops the table.
- This changes the FFN regions' inputs (one-time recompile).
- `verify_ops_weights` now checks the rows via `Ld["enorm"]`.

**No duplicate copies on the torch path.**
- The NKI MoE paths free the torch experts when they build the kernel layouts (`_free_torch_experts`).
- The embedding (0.125 GiB) could move to the host (`embed_on_host`, the v1 design) in a later change. The router
  gate is needed as is.
- Non-tensor reserve (j172): shared scratchpad 1.06, NEFF code 0.34, DMA rings 0.14, runtime ~0.03 = 1.57 GiB. The
  scratchpad is sized by the largest region (the torch MoE over 4 x 1024 gathered prefill rows); the NKI MoE prefill
  or smaller prefill row buckets would shrink it.

**Pools to the edge.**
- Budget: 24 GiB per core - 1.57 reserve - 0.5 margin - 17.73 weights = **4.20 GiB of KV**, which is about 3920
  global + 128 local pages.
- CPU check at 3900 / 128: 21.91 GiB of tensors. Add the 1.57 reserve and the 0.11 of per-step buffers and that is
  23.59 GiB, a 0.41 GiB margin.
- **Recommended: 3800 global / 128 local pages per rank** (about 0.5 GiB margin, +1.75 GiB of global KV vs 2050):

| layout at 3800 pages | resident global KV | vs today |
|---|---|---|
| v1cp-c32 (pair-replicated) | 4 x 3799 pages = 1.95M tokens | 1.9x |
| v1cpsg-c32 (replicated region 3031 + split 768 per rank) | 12,124 + 6,144 pages = 2.34M tokens | 2.2x |
| v1cps-c32 (all split) | 8 x 3799 pages = 3.89M tokens | 3.7x |

- All three still fit a 1,048,576-token request.
- Pure split is the most HBM-efficient: a split page stores its tokens once per pair, a replicated page twice. With
  per-row folds in `decode_gather` (attn item 3) it also loses nothing at short contexts, so it is the target; the
  gated split is the bridge until then.
- Local pages: 128 covers 8 sequences per group at prefill chunk 1024 (14 pages each, plus prefix windows). A chunk
  of 2048 (the sim's v5 option 2) needs 22 per sequence, so about 192 local pages (+0.19 GiB).

**Host KV tier vs the sim.**
- The engine's C32 host tier is 4096 pages per group, about 4 GiB per core of host DRAM: a rank stores each spilled
  global page of its stripe at 1 MiB.
- The sim's AgentX runs assume `prefix_host_tier_gb` = **23 GB per core** (mkpreset default; the v7 runs `C_nohost`
  vary it), so the sim's host tier is about 5.7x the engine's.
- Matching it needs host_pages of about 21k per group: ~1.4 TB of host DRAM over the node, which competes with the
  weights' page cache (1.13 TB) for the 2 TB.
- Eviction policy today: idle sessions' prompt pages stay on the device as prefix-cache nodes and are evicted
  least-recently-used, leaves first, only when an allocation needs pages. They are spilled synchronously at the
  start of that step: a blocking device-to-host copy, about 16-32 MiB per page over the owner ranks.
- The sim models a write-through tier, where complete prompt pages are copied as prefill produces them, so an
  eviction frees HBM immediately and never stalls a step.
- Suggested for scaffold:
  - a write-back of idle sessions' pages during decode-only steps, or a background copy, so evictions become drops;
  - a host budget set from the sim's v7 result once it lands (batch14 is in progress: only `C_nohost_s1` = 192.7
    tok/s/chip had finished when I looked).

**Device items for scaffold's next load:**
- Read HBM in the service launch (`tools/long_checks.py` reports `hbm_core0` per case) at
  `ERGO_PROFILE_OVERRIDES="layout=v1cpsg-c32,global_pages=3800,local_pages=128"`, with m64k_t1 + v900k_needle.
- Expect the total at or below ~23.5 GiB. If the scratchpad or rings grow under new shapes, step back to 3600.

## 8. FP8 (E4M3) global KV (operator decision 2026-12-03; engine side, CPU-proven)

**Format, agreed with attn** (INTERFACES "FP8 global KV"):
- Global layers' K / V pools hold E4M3 bytes in uint8 storage `[P*128, 1, D]` (index_copy has no fp8 kernel) plus fp32
  per-token scales Ks / Vs `[P*128]`.
- `s = amax|x| / 240` per token and KV head; clamp to +-240, Trainium's E4M3 max.
- Local layers stay BF16.
- Switch: layout `global_kv_dtype="fp8"` (CP layouts). Presets `v1cpsg8-c32` (gated split, 6531 replicated + 768
  split pages per rank at 7300 global pages) and `v1cpsg8-c32-t` (truncated device check).
- The service's `/config` reports `kv_dtype` = `{"local": "bfloat16", "global": "fp8_e4m3"}`, the AgentX tasks'
  `evaluate.kv_dtype_ok` contract.

**Engine:**
- `kvquant.py` quantizes on write in the CP decode and prefill regions (all-gathered rows, owner slots).
- The prefill chunk region dequantizes the page-gathered chunk to bf16, so `prefill_cp_flat` is unchanged. Decode
  passes `Ks` / `Vs` as `[P, 128]` views to attn's `decode_gather(_dyn)` (FP8 on main 4c502a3, device timing j199).
- The host tier spills and fills the uint8 pages plus their scale rows.
- Decode also picks `decode_gather_dyn` (per-row fold counts) per batch with attn's `prefer_dyn` cost model.

**Why per-token scales** (CPU study, real checkpoint, 8 layers, 8192-token d16k prompt, global layers 3 and 7,
attention output of the last 512 queries vs fp32; `docs/perf/data/fp8_kv_study_8k.json`):

| KV | layer 3 | layer 7 |
|---|---|---|
| BF16 | 0.23 % | 0.20 % |
| FP8, per-token scale | **2.7 %** | **2.2 %** |
| FP8, fixed per-head scale, calibrated amax (x1 / x2 / x4 headroom: same) | 3.2 % | 3.0 % |

The error comes from E4M3's 3-bit mantissa, not its range. K amax per head is 8-23, V amax 8-25.

**CPU proof:**
- `test_neuron_ops_dp_cpu.py`: FP8 cases (CP over 4 groups; gated split TP16 x DP2, per-layer and 4-layer blocks)
  match a RefOps whose global KV writes go through the same `kvquant.roundtrip`, token for token. The workloads
  include requests longer than one stripe, prefix hits and host-tier spill / fill.
- `tests/test_cp_attn_index.py` covers the quantizer bounds, the `/config` contract and the dyn / static pick.

**The task's tf gate with FP8 KV on the CPU reference** (`tools/fp8kv_compare_cpu.py`): the reference's tiered
teacher-forced comparison over the 5 oracle records, with every global layer's K / V passed through the E4M3 round
trip and everything else fp32.
- Task tiers (A: margin >= 5.0, no flips; B: 1.5-5.0, at most 10 flips): **tier A 0 / 515, tier B 3 / 113**
  (code_fib 87 and 236, reason_train 86: margins 2.71 / 2.36 / 2.01), tier C 13 / 62 (reported only).
- So FP8 KV alone uses 3 of the 10-flip tier-B budget. The task sized that budget on BF16-activation runs, which flip
  2-6 there, so the device engine with BF16 activations plus FP8 KV will be close to it. The device tf gate decides.
- The long records (16k-200k) are not affordable on the CPU reference.
- Data: `docs/perf/data/fp8kv_compare_oracle_cpu.json`.

**Page budget** (`tools/hbm_budget.py --layout v1cpsg8-c32`): an FP8 global page costs 0.516 MiB per rank (16 layers:
0.5 MiB of bytes + 16 KiB of scales).
- The edge is 7600 global pages (24 GiB - 1.57 reserve - 0.5 margin - 17.73 weights).
- **Recommended 7300 global / 128 local**: 21.78 GiB of tensors, about 23.46 GiB with the reserve.
- That is 1.92x the 3800 BF16-equivalent pages. Gated split: 32,268 pages = **4.1M tokens** of resident global KV
  (BF16 gated at 3800: 2.34M; today v1cp at 2050: 1.05M).

**Device items for scaffold's batched load:**
1. Truncated, against the fp32 CPU reference: `cp_check device --layout v1cpsg8-c32-t --weights
   shards:/scratch/models/ergo/shards-v1-c32:4 --global-pages 48 --local-pages 64` + `cp_check ref`.
2. In the service launch: `ERGO_PROFILE_OVERRIDES="layout=v1cpsg8-c32,global_pages=7300,local_pages=128"`. Run
   `tools/long_checks.py` (m64k_t1, v900k_needle, HBM) and the task's tf / fr gates (`tools/agentx_device_smoke.py`),
   and check `/config` kv_dtype.
3. Device-check any new on-device slicing (lesson from j189): the FP8 writes use `index_copy_` on uint8 pools, and the
   prefill dequant uses `view(float8_e4m3fn)` after `page_gather`.

## 9. Whole-step decode region for C1 (DESIGN v8 L5; CPU-proven, device items pending)

**What it is.** The 64 layers plus the embedding and the LM head run as one compiled decode region, with the
collectives inside. Predicted: C1 TPOT about 48 -> 37 ms, as the ~14 ms of region skew per token goes away.

**How to use it.**
- Set the engine option `block` to the layer count, e.g. `engine_options="block=64;cp_fixed_pages=2048"`.
- The block path (scaffold's) folds the embedding into the first block and the LM head into the last. With
  `block >= layers` that is one region, so nothing in `model.py` changed.
- `cp_fixed_pages` (engine2) builds the CP decode indices at a fixed page count and always uses
  `decode_gather_dyn` (its folds per row come from the row lengths, so the fixed table size costs nothing). Without
  it, every power-of-two page bucket would be its own 64-layer graph. With it there is one graph per row-count
  variant:
  - `ridx` padded to 1 / 2 / 4 rows;
  - x 2 under the gated split (steps with and without split pages).
- Sizes: 2048 = one 1M request's stripe at CP4 (v1cp); 1024 covers the gated split.

**CPU proof.** `test_whole_step_decode_equals_blocks` runs a 32-layer tiny model, decoding as one region
(block = 32, fixed 64-page indices) and as 16-layer blocks. The tokens are identical:
- CP4 (TP2 x DP4);
- gated split + FP8 KV (TP16 x DP2).

**Estimates for one 64-layer decode graph at C1 shapes (B 1-4 rows).**
- **Compile time:** linear in the layers per region (j127: 10.3 / 7.8 / 7.8 / 10.8 s per layer at L 1 / 4 / 16 /
  64 for torch layers; 691 s at 64). The real decode layer (CP attention with NKI calls, 4 FP8 experts, 2-4
  collectives) is heavier: about 12-20 min per graph.
  - With `cp_fixed_pages`: 2 graphs typical (1 real row: with / without split pages), at most ~6.
  - The warm-up's rank-split precompile compiles them in parallel: about 20-40 min of warm-up, once per cache.
- **NEFF code HBM:**
  - j127's NEFF sizes grow linearly: 0.73 MB (L 1), 2.16 (L 4), 8.0 (L 16), 32.7 MB (L 64).
  - The engine's real 16-layer decode blocks in the bring-up compile cache are 26-32 MB, about 1.7-2 MB per layer, so
    a 64-layer graph is about 110-130 MB.
  - Two graphs ~0.25 GiB, six ~0.75 GiB, against today's 0.34 GiB of NEFF code in total.
  - Budget it against the KV pages: about 250-750 global BF16 pages (or about 2x FP8 pages) per core. The 16-layer
    block graphs are then no longer needed for C1.
- **Shared scratchpad:** decode rows are few, so the per-layer intermediates are small (MoE over 4 x 16 gathered rows).
  The region should stay under today's 1.06 GiB, which is set by the prefill MoE region. A device readout settles it.

**Device items for scaffold's loads:**
- C1 service launch with `ERGO_ENGINE_OPTIONS="block=64;cp_fixed_pages=2048"`.
- Measure the warm-up compile time per graph, HBM (`model_code`, `model_shared_scratchpad`) and C1 TPOT p50 / p90
  against block 16. Run m64k_t1 and the task's fr gate for correctness.

## 10. C1 decode step and prefill regions on device (engine2, 2026-12-04)

**C1 decode step (B1, full model, moe_decode=nki one copy, cp_fixed_pages 2048, ctx 8k; decode_bench):**

| change | step | notes |
|---|---|---|
| j234 (before) | 94 ms | begin (host index build) 32 ms while the device idles |
| ERGO_STEP_THREADS=1 (329069b) | 65 ms (j279) | begin 1 ms: 64 ranks x 4-8 torch threads oversubscribed 192 vCPUs |
| 1-row attention bucket (5f79fd2) | 64-65 ms | attention launches at 1 row per group, not 8 |
| [q k v] one all-gather + rmask_all (19cd242, moe 89373f4) | 64.3 ms (j288) | ~95 collectives fewer per step |
| block=64 (whole step) | 70 ms (j279) | slower than block 16: dropped |
| ERGO_DECODE_ROWS=8,... (j309 / j313) | 60.1 ms | MoE and attention at 8 rows; service B1 p50 60 ms, fr A 0 B 4 |
| MoE rows 1 + attention launches 8 (ERGO_DECODE_ATTN_ROWS, 5abccb7; j322) | 50.9 ms | = 91dce68's 50.7 ms (j280 / j314) |
| + local_attn=fused (attn) at the 8-row launches (j322) | 47.8 ms | fused at 1-row launches was only -2.2 ms (j309) |
| + ERGO_GATE_PRE=1 (scaffold, e561b7a; j322) | 46.6 ms | service B1 p50 47.0 / p90 49.0 ms, full fr gate A 0 B 2 |

**Step pipelining (j326, ERGO_PIPELINE=1, C1 profile):** step N+1 launched before N's tokens are read (the fed ids
come from N's head pair on device; engine 4c01ab9, scheduler / runner scaffold b340782): decode_bench C1 B1 -4.3 ms
(46.6 -> 42.3 at 8k, 46.9 -> 42.8 at 128k); service B1 step-to-step p50 49 -> 40 ms, full fr gate A 0 / B 4 (j326),
A 0 / B 2 (j327).

**Determinism of prefill (j326 / j327, moe):** with ERGO_MOE_PLANES_BF16=1 the nki2 prefill kernel accumulates a
token's routes in bf16 per-program planes whose program / add order follows global work-item indices, i.e. depends on
the OTHER rows of the step (co-batched prefills, SP chunk split): a request's prefill output moves by bf16 ulps with
batch composition in every layer. j326's unpipelined C1 gate hit a tier-A flip (reason_train step 143, margin 5.57,
prefill path) that reason_train alone never shows (6 / 6 identical runs on HEAD and on j322's commit, j327). Decision
(lead): ERGO_MOE_PLANES_BF16=0 in the C1 and C32 profiles (fp32 planes: ~1e-7 batch dependence; ~5 % prefill tok/s);
moe makes the add order batch-independent later (deterministic kernel).

**Why the j280 (50.7 ms) vs j288 / j307 (64 ms) gap (j314 / j317 / j322):** not a regression. At 91dce68 the MoE /
FFN rows followed DECODE_ROWS (1 per group at C1, T = 4) while attention launches used ROW_BUCKETS (8 rows).
5f79fd2 put attention at 1-row launches, which carry a fixed ~0.27 ms per layer (attn j316); the rows-8 fix then put
the MoE at 8 rows too (more routes per layer). Per-layer (block=1) every kind is equal or faster at HEAD than at
91dce68 (j314); trees of the window at rows 8 all measure ~60-61 ms (j317). The best split is MoE 1 + attention 8.
Correctness notes: MoE at T = 4 needs ERGO_MOE_WIDE_FIN=0 (the wide epilogue NaNs at T <= 16 with SCRATCH_OUT=0,
moe j319; default off since 5286c49) and ERGO_MOE_SCRATCH_OUT=0 (the scratch path could leave NaN; default 0).
Timing jobs since j322 interleave cells and re-measure any sample whose block-launch host time exceeds 11 ms
(decode_bench --contam-ms; host contention from other agents' CPU work inflated j317's later cells by up to 9 ms).

Service (C1 profile before j322, j288 trace): B1 decode p50 ~70 ms; the full fr gate passes (tier A 0, tier B 2 / 10).

Where the ~53 ms of device time goes (j288, block=1 synced split at R 1; each figure includes ~0.2 ms region floor):
MoE nki 1.50 ms x 63, local attention 1.16 ms x 48, CP attention 1.51 ms x 16; collectives (in-region per call, slope
of 1 vs 8 chained calls): MoE gather 50 us, MoE world reduction 64 us, attn_tp all-reduce 17 us, CP all-gather 19 us,
CP all-to-all 25 us -> ~9 ms per step. The [a | x] world all-reduce fusion is near break-even by these numbers (parked).

**Prefill regions:** per-layer nki2 SP prefill (block_prefill=1) at 4096 rows: 3,626 tok/s, 1,130 ms per step
(j296; MoE nki2 63 x 13.8 ms = 72 % of the synced time) - as fast as block_prefill=2 was (3,413 tok/s, j236/j242),
correct, and HBM-safe (block_prefill=2 fp32 fails nrt_tensor_allocate). The C1 / C32 profiles keep block_prefill=1.

**C32 correctness (parked; docs/perf/multirow-block-decode.md):** decode with more than one row per DP group inside multi-layer block regions corrupts rows
> 0 of every group on device (j261 / j273 / j281 / j285 / j287 / j291 / j296; CPU exact). Not the MoE kernels, the
dyn / static CP kernel, SP, the host-shipping switches, the embed / head folding, or the a_out scatter (place_gather
did not fix it). Until fixed: C1 runs max_decode_rows=1 (R 1, clean); batched decode needs block=1.
