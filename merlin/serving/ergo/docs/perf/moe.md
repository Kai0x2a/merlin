# MoE performance status (moe agent)

Synthetic 64-rank layer benches unless noted (`ergo/neuron/bench/bench_moe_layers.py`, v1lite-c32 collectives,
attention TP16 x DP4, EP64 whole experts, 4 experts per rank). Per-layer numbers are slopes or chained-N / N minus a
floor; wall clock only.

## Prefill MoE (nki2, parked 2026-12-06)

Default path at SP 1024 rows per group (4096 gathered rows), bf16 planes + bf16 reduction (the C1 / C32 profiles),
det order: **~7.4 ms per layer** (j359 slope; j368 / j374 7.4-7.8). Lead's target was <= 5 ms; parked because the sim
prices the remaining in-kernel gain (~0.4 ms / layer) at ~+2 % on scored C32.

Pieces (j359, ms / layer, each chained 3x against a floor):

| piece | ms |
|---|---|
| DP all-gather of the group rows ([1024, 8192] bf16 -> [4096, 8192]) | 2.20 |
| NKI router (all 4096 rows) | 0.52 |
| device work tables (`moe.prefill_tables_dev`) | 0.75 |
| prefill kernel (incl. plane zeroing) | 2.04 |
| plane sum | ~0 |
| shared expert (world 128-column slice, all rows) | 0.38 |
| [T, 2H] world reduction (RS world + AG attn_tp) | 2.28 |
| whole layer | 7.41 |

- **Collectives are bandwidth-bound** (j366: both grow ~1 ms per +512 rows per group above 256): the DP all-gather
  moves 48 MiB into each rank at ~22 GB/s (the attn_dp group {r, r+16, r+32, r+48} spans 4 chips); the world RS ~55
  GB/s. A rank map with each DP group on one chip loses more on attention's TP16 collectives (sim verdict 2026-12-06).
  An all-to-all dispatch of routed rows only would need a worst-case static capacity as large as the gather.
- **Kernel** (j376 / j387 attribution bits `dbg`, 4 items per program at random routing): matmuls ~0.84 ms, weight
  DMA beyond overlap ~0.2, plane zeroing ~0.2, scatter ~0.07, x-row SWDGE gather ~0.025-0.05, x transposes ~0.04, and
  a **~0.74 ms floor (~185 us per item) of serialized small-instruction chains**: per-item table loads, relu / h
  stage, 32 h transposes, the ds broadcast (16 x ones-matmul + copy + multiply) and the RMSNorm's 16 nw chunks, PSUM
  evacuations. Next lever if picked up: restructure the per-item epilogue into fewer, larger instructions (estimated
  -0.3 to -0.5 ms / layer, 1-2 days).
- **Opt-in, not default** (on main):
  - `ERGO_MOE_PREFILL_LOCAL_ROUTER=1` + `ERGO_MOE_PREFILL_SPLIT_GATHER` (default 1 under it) +
    `ERGO_MOE_PREFILL_NOZERO=1`: router on each group's own rows, routing gathered ahead of the rows, no plane zeroing
    (first route written, later ones added, untouched rows selected away by the det tables' `touched`). j368 / j374:
    ~7.0 ms vs 7.5. **Not bitwise-equal to the old path on device** (j387: sum over ranks of max |new - old| =
    6.1e-5 in both the bf16 and the fp32 config; small, not stale data; source not found - suspect the split gather
    reading the small routing gather after issuing the big one, engine2's late-read pattern). Needs the cause found
    or an fr gate before any default. The packed [rows | routing] gather variant was 0.5 ms slower.
  - `ERGO_MOE_PREFILL_XPF=1`: the next item's x rows gathered during the current item (bitwise the same; the gather
    is only ~25-50 us, j388 measures it).
- Deterministic order (`ERGO_MOE_PREFILL_DET=1`, default): batch-independent accumulation (j330: no cost).

## Decode MoE (C1 / C32)

Defaults: wide epilogue (`wide_keep`), TensorE column tiling `ERGO_MOE_CTILE=2` (j350: C1 B1 p50 40 -> 38 ms),
`ERGO_MOE_SCRATCH_OUT=0`, host `rmask_all`. Measured and not worth it (opt-in or dropped): FP8 activations (full or
up-only: ~0 to -12 us / item, ~3-4 % error), fused router + EP kernel (-5 us), column tiling by output chunk (no gain,
j378), dq / dpf DMA variants, EP8 x ETP8 (j310) and intra-chip EP16 x ETP4 (j336). Carry port for the multi-row block
bug: origin branch moe/carry, pending engine2's j389.

## C1 decode step: where the MoE stands (2026-12-06, estimates from the measured pieces)

Today's C1 profile (block 16, ctile 2, wide epilogue): plain step ~38 ms (B1 p50, j350), DSPARK verify step (S 4)
~53-56 ms. MoE per layer (synthetic, in-region, one real row per step: j310 / j334 minus the ctile / wide gains) ~0.38
ms -> **~24 ms of the 38 ms plain step (~63 %)**; at 4 verify rows in one group ~0.55 ms (j336: 585 us incl. floor)
-> **~35 ms of the ~55 ms verify step**. The rest (~14 / ~20 ms) is attention (local + CP global), embed / head and
the drafter.

Per C1 B1 MoE layer, ~380 us:

| piece | us | floor / note |
|---|---|---|
| row all-gather over attn_dp (in-region) | ~50 | collective latency |
| fused router + tables kernel | 33 | |
| EP kernel fixed cost (wide epilogue) | ~70 | prologue, epilogue, barriers |
| expert items on the busiest rank: 1.3 x ~124 us (ctile 2) | ~160 | HBM floor 64 MiB / ~850 GB/s = **~75 us per item** |
| world all-reduce of [routed / shared] (in-region) | ~64 | collective latency |

- **HBM floor for the expert weights:** 8 routed experts x 64 MiB = 512 MiB per layer. EP64 puts each expert on
  one rank, so the busiest rank reads >= 1 expert: ~75 us per layer at 1 row (1.3 items on average at C1's random-like
  routing, ~100 us); at 4 verify rows (32 routes, busiest rank ~2-3 items) ~190 us. Today: ~160 us of items at 1 row,
  ~400 us at 4 rows.
- **Non-weight overhead is the larger part at 1 row:** collectives ~114 + router 33 + kernel fixed ~70 = ~217 us per
  layer, ~13.7 ms per step.
- **Next levers, none cheap:** (1) the item's weight-DMA / TensorE overlap (124 us vs the ~75 us DMA floor;
  ring depth, trigger queues and down prefetch did not move it, and finding why needs device profiles);
  (2) the per-layer fixed cost (epilogue / prologue instruction chains, like the prefill kernel's); (3) fewer
  collectives per layer (the [a | x] world all-reduce merge measured near break-even in-region, engine2 j288).
  Each is worth ~1-4 ms per C1 step at most.

## Prefill MoE: routed-row all-to-all dispatch - sized and dropped (2026-12-06)

- The world-sliced row gather (each rank all-gathers its 1/16 slice of the group's rows over the world) is no
  faster: j398 2.09-2.21 vs 2.08-2.14 ms for the 64 MiB result - a ~30 GB/s per-core receive bound whatever the
  group (j86's 0.36 ms row was total bytes across ranks). RS + world AG for the reduction: 2.34 vs 2.26 ms.
- Routed-row dispatch needs a static per-(group, dst rank) capacity. Real routing (j294 dump, C1 fr prompts, 63
  layers x ~1000 consecutive tokens; `~/ergo-work/moe/capstat.py`) clusters: tokens per dst rank per window
  max/mean median 3.6-4.9, p99 5.9-8.0; at 896-token windows the worst rank received 642 of 896 tokens. A safe
  capacity for a 1024-row group chunk is ~650-700 rows per pair -> ~44 MiB received per core vs 48 MiB for the gather
  (~-0.2 ms / layer), plus an overflow path (a static graph cannot skip a collective: a dense fallback selected on
  device costs dense + a2a) and a separate combine / shared reduction. Dropped.

## C32 decode MoE at 16-64 rows per group (batched DSPARK verify, 2026-12-06)

- **j399's 8 -> 16 row jump (MoE 117 -> 368 ms per step) was a row bucket + cutoff effect:** decode_bench's buckets
  (1, 8, 64, ...) padded 16-64 rows to R 64, and `kl_layer` sends R > 16 to the prefill paths; with no
  `moe_prefill` in the bench config that was the torch dense body (~5.8 ms per layer). The served C32 profile
  (`moe_prefill=nki2`) would have run nki2 there.
- **Per-layer slopes** (synthetic, 64 ranks, multi-layer region: the block=1 per-region overhead, ~1.1 ms, comes on
  top), j414 / j417:

  | rows / group (T) | NKI decode, chunked | one-pass (`ERGO_MOE_DECODE_1PASS=1`) | nki2 (bf16 planes) |
  |---|---|---|---|
  | 8 (32) | 0.57-0.71 ms (fused router, RC 128) | - | - |
  | 16 (64) | 1.63 (2 passes) | **0.78** | 1.11 |
  | 32 (128) | 3.30 (4 passes) | **1.09** | 1.32 |
  | 64 (256) | 6.21 (8 passes) | 2.23 (2 passes) | **1.32** |

  The chunked path pays ~0.8 ms per 32-row pass (torch router + tables + a full routed-weight read). One-pass
  reads the weights once per 128 rows; its multi-tile epilogue skips empty 128-row tiles at run time.
- **Device accuracy** (j417 `c_dec1p`, one-pass vs chunked, layer output): R 32 0 / 2.7e-9 relative (bench
  routing / every token on experts 0-7: four full epilogue tiles on two ranks, none elsewhere); R 16 6e-4 (column
  tiling 2 at T <= 64, fp32 order).
- **Setting for batched verify:** `ERGO_MOE_DECODE_1PASS=1 ERGO_MOE_DECODE_MAX_ROWS=32` with the 16 / 32 row
  buckets (scaffold's `dspark_batch_env`) and `moe_prefill=nki2` (R 64): ~+4 / +24 / +38 ms per step at 16 / 32 /
  64 rows per group against the 8-row slope. Both flags are off by default (fr gate before a profile adopts them).

## Prefill MoE: E4M3 rows before the gather - measured and dropped (j411, 2026-12-06)

- `ERGO_MOE_PREFILL_FP8_X=1` (rows quantized per row before the DP gather, half its bytes; the kernel's double_row
  up projection): SP 1024-row layer 7.99 ms (uint8-bits gather) / 8.31 ms (float8 gather) vs 7.37 ms bf16, layer
  output 2.3 % relative to bf16. Slower, not the bounded -1.2 ms; stays off (no gate).

## C32 fr regression: nki2 default path wrong on device (found and fixed 2026-12-06)

- **Symptom** (engine2 j424 / j437 / j444): C32's batched fr gate failed after j383. A lone DP group's 30-row
  prefill tail (row bucket 64) went wrong at layer 1's MoE output (hidden rel 0.35), while the 8-row tail (bucket 16,
  the NKI decode MoE) stayed clean.
- **Cause:** two default-path changes of mine after 08000e9a. c4594ca made the det work tables
  (`prefill_tables_dev(det=True)`) return through the no-zeroing branch (slot_w via a [.., 2] index_select + column
  slice, with slot_first / touched built) even with ERGO_MOE_PREFILL_NOZERO off. cd66fb8 grew W by 2 rows for the
  x-row prefetch, also with ERGO_MOE_PREFILL_XPF off. One or both lower wrongly on device (not bisected). **The CPU
  simulator run was exact, and the engine CPU tests and the lone-group CPU test passed: only a device check caught
  it.**
- **Device evidence:** j450 synthetic layer at R 64 (T 256), relative error vs the torch MoE: main's nki2 0.687
  (lone group, zero or random pads, and with all rows real), restored nki2 0.0022, NKI decode MoE 0.0011. j451 (real
  4-layer model): layer-1 MoE output rel 0.35 -> 0.0032, fr agreement 877 -> 915 / 950.
- **Fix:** baeeb45 (main: the push after it) restores the j383-era default path: the det branch only under NOZERO,
  W + 2 only under XPF, x_cols only for the packed buffer. NOZERO / XPF stay off (that code is what went wrong on
  device). fef49da (same push): the torch MoE on the kernel copy reads load-time canonical up scales instead of an
  in-region sqrt + int32 bit snap (106cea3), which was wrong on device too (engine2 j451 (l): 922 / 950 again).
- **Rule since then** (COMMON_BRIEF): any default-path device change gets a device equality check at the served
  row buckets before it is pushed; CPU / simulator equality is not enough.

## C1 decode MoE item: at its weight-stream floor (2026-12-06)

- **The item is DMA-stream bound, PE fully hidden** (j439, C1 shape, 1 item per rank, 64 ranks): full item 121 us;
  TensorE work cut to 1/64 / 1/16 (dbg 2) 123 us; no weight DMAs (dbg 1, all PE work kept) 0 us above the 0-item
  floor; the item on one LNC2 core per chip 125 us (HBM shared by neighbours does not matter). A DMA / PE overlap
  restructure would save nothing.
- **The stream does not go faster with the kernel's knobs** (j440, 3 items per rank, per item; baseline 125.1 us):
  SWDGE as a third trigger queue 141.9, 16 KiB runs ring 2 / 3 152.1 / 142.6, 32 KiB runs 171.2, ring 6 122.7
  (-2 %, noise level), ring 8 126.3. 64 MiB in ~125 us is ~270 GB/s per physical core (~62 % of 16 DMA engines x 27.2
  GB/s) with HWDGE dynamic-address DMAs of [128 x 8 KiB].
- **Line closed** (2026-12-06) on j439 / j440. Static descriptors (dge none, which would need one guarded item copy per
  local expert slot for static addresses) were not measured: two probe runs (j439, j455) were invalid because the
  compiler dropped the unread DMA stream; the corrected probe (j461, every partition of each slot read) reports as a
  footnote here.
- Remaining C1 MoE levers are the per-layer fixed costs (collectives ~114 us, router 33 us, kernel fixed ~70 us).

## C1 decode MoE fixed costs: kernel side closed (2026-12-06, j469)

- Per layer at C1 shape (64 ranks, synthetic, d_null 26 us subtracted): row all-gather 153 us, [routed | shared]
  reduction 217 us in j469 - a slow job: j487 (today's main and j282's code interleaved x 3 in one job) gives ~80-130
  us for each, the same for both codes and as j282 (76 / 108); collective timings vary ~+-20 % within a job and up to
  ~2x between jobs (interleave A/Bs in one job) -, router + tables 38 us, EP
  kernel fixed chain at 0 items ~68 us of which the epilogue ~31 us (dbg 8) and the x transposes ~0 (dbg 4).
- Fused router + EP v2 (`ERGO_MOE_FUSED_EP=2`: per-program table sets - no 6 table core barriers -, the router's x^T
  reused, ctile): device bitwise equal to the default at R 1 / 8, but no faster (0 items 130.9 vs 132.6 us, 1 item
  259.0 vs 258.6, whole layer 639.8 vs 607.6): the barriers and the second transposes were never the cost. Off.
- Left in the kernel: the epilogue (~31 us; maybe half trimmable, ~1 ms per C1 step) and the router chain (~38 us).
  The collectives are the C1 lever (two 64-rank collectives per layer).
