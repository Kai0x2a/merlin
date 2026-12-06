# Multi-row decode corruption inside multi-layer regions (engine2, open, parked 2026-12-04)

Status: **parked** (lead / operator timebox, 2026-12-04). C32 decodes in per-layer regions (`block=1`), which is
correct with up to 8 rows per DP group (j261 / j288 / j296 / j299: batched fr gate tier A 0). C1 (1 row per group) is
not affected and keeps `block=16`. This note is for the Neuron toolchain team and for whoever picks the bug up.

## Symptom

With R >= 2 decode rows per DP group, a decode step run as multi-layer regions (`block_body`: several layers' attention
+ MoE / FFN, with collectives, in ONE compiled region; `block >= 2`) gives wrong hidden rows for **rows > 0**. Row 0
stays exact. The same step in per-layer regions (`block=1`) is exact for every row. Seen on the full model, 64 ranks,
layout `v1cp-c32` (attn_tp 16 x dp 4, CP4 over the DP groups for the global layers), bf16, Neuron lite backend.

## Instrument

`python -m ergo.neuron.engine.decode_bench ... --configs '[{..., "xprobe": {"case": "mix8", "blocks": [2]}}]'`
(`ergo/neuron/engine/decode_bench.py`, `xprobe`): one decode batch, zeroed pools, run once with `block=1` and once with
`block=2`; rank 0's rows of group 0 compared per layer (relative L2 error per row). Inside the block regions,
`block_body(trace=True)` returns every layer's output rows and, per local layer, the attention-core tensors: `h`
(normed input rows), `qkv`, `q`, `k`, `kw` (this step's K read back from the pool after the write), `o` (pre-o-proj),
`part` (o-proj partial), `y` (after the attn_tp all-reduce), and the indices as the region sees them: `sw` (write slot),
`sr` (read slots), `kp` (key positions), `qp` (query positions).

## j304 (main 51564c4, the timeboxed root-cause job): what it rules in and out

Cells (mix8: 8 rows per group, distinct tokens, contexts 90 .. 16850):

| cell | layer 0 `h` rows > 0 | layer 0 output | layer 1 `h` rows > 0 |
|---|---|---|---|
| baseline (NKI decode MoE, row bucket 8) | wrong (1.2-1.45) | wrong | wrong |
| torch MoE, **row bucket 16** (dp x R = world: `Coll.red` reduce-scatter + all-gather) | **exact** | **exact** | wrong (1.15-1.4) |
| torch MoE, row bucket 8 (`Coll.red` small-row path: world all-reduce + `index_select(gsel)`) | wrong | wrong | wrong |
| `attn_kv_dep` (pool reads data-depend on the pool writes; local + CP) | wrong | wrong | wrong |
| `attn_cur_kv` (current token's own k / v, no pool read-back) | wrong | wrong | wrong |
| `attn0_split` (embed + first attention in their own regions) | exact (by construction) | **exact** | wrong |

In every cell: **the indices are exact** (`sw`, `sr`, `kp`, `qp` relative error 0.0 for every row), and the K
read back from the pool equals the K just computed (`kw` == `k` to 1e-3). So the pool writes land where they should,
with the right values. That rules out a KV offset / init problem and the pool read-after-write ordering hypothesis
(kv_dep and cur_kv change nothing).

**The first wrong tensor is the attention input `h = rms(x.index_select(0, rows))`** of the first layer whose `x` came
out of a collective inside the region:

- baseline: layer 0's `x` is the embedding (`embed_body`: gather + `Coll.red`) inside the first block -> `h0` wrong.
- row bucket 16 (reduce-scatter path) or embedding in its own region: layer 0 is exact end to end (attention,
  MoE, output rows as exported by the trace), but layer 1's `h1` is wrong although layer 0's output rows, as exported
  by `tr_x.append(x.clone())` at the end of layer 0, are exact.

So the hidden rows are right when cloned right after the MoE / FFN collective and wrong when the next layer's attention
reads them (`index_select(0, rows)`, then RMSNorm). Row 0 is never affected. This looks like the region's buffer holding
`x` (the output of a collective: `all_gather` / `reduce_scatter` / `all_reduce` + `index_select`) being overwritten or
read out of order before the next layer's gather of it, i.e. a buffer-liveness / scheduling problem around collective
outputs in large regions. It is not in our index math. The small-row `Coll.red` path (c6f6155) makes it show at layer 0
already; the reduce-scatter path only moves it one layer later. It is therefore not a regression in the
6693b4d..cc6b960 window. j209 passed the batched fr gate at block=16 because its gate saw at most 2 rows per group in
about 70 decode steps (`smoke/steps.jsonl`), and the errors on row 1 fell into tiers B / C.

## Earlier jobs (same bug)

- j261 / j298: batched C32 fr gate fails at block=16 (tier A flips), passes at block=1.
- j281 / j285 / j287 / j291: `a_out.index_copy_` chained per layer kept only row 0 right; `fresh_a` (a fresh in-graph
  buffer per layer) and `place_gather` (gather + `where` instead of `index_copy_`) did not help. j299: the o-proj partial
  is already wrong for rows > 0, upstream of the attention all-reduce; `attn_ar_mode` ag_sum / dep changed nothing.
- `ergo/neuron/bench/repro_index_copy.py` (1 core, no collectives, `index_copy_` patterns in one region): every case
  exact (j299). **The bug needs collectives inside the region**, which matches j304.

## Second reproduction: the DSPARK drafter head (dspark, j338 / j344 / j346, 2026-12-05)

The same mechanism, in a much smaller region, found by the dspark agent: the drafter's head region (an LM-head shard
matmul + 3 chained WORLD all-gathers of [max, argmax, ...] per Markov step) returned [0, 0, d3] on device where CPU
gives [d1, d2, d3], on all 64 ranks (j346, CHECK `head_j338`). Per-step values consumed right after their all-gather
are right; values read from an EARLIER all-gather's output only at the region's end come back 0.0; only the last
gather's output is right (`head_dbg_a0`). Padding the payload to 128-multiples does not help (`head_a128_nocarry`);
carrying every earlier value forward inside the next gather's payload (so each collective output is consumed before
the next collective) makes device == CPU exactly (`head_a0_carry`, all ranks, windows 4096 / 2048 / 1024).
A tiny region with only 3 chained world all-gathers read at the end is exact (j344 `late258` / `late384`): the region
needs more work in it (here the LM-head matmul) for the bug to show - as in the decode blocks.
Code: `ergo/dspark/drafter.py` `prop_head(..., carry=False, dbg=True)`; harness `python -m ergo.neuron.bench.bench_drafter
--check` (dspark's bench, synthetic weights, 64 ranks, no target model).

Workaround rule that follows (both reproductions): inside a compiled region, consume every collective's output
(feed it into the next computation) before the next collective is issued; never keep a collective's output to read
later in the region.

## Carry-forward in the decode blocks (j365 / j373 / j381 / j389, 2026-12-05; parked again)

Option `carry` (neuron_ops._Carry, default off): the layers' hidden rows x ride inside the payload of every
collective issued in the region (all-gather / all-to-all exact, attn_tp all-reduce x / G, the world reduction the
gathered x / W), so x is never read after another collective; torch FFN / MoE bodies only (moe's port of the NKI
decode MoE is drafted on branch moe/carry, not merged). Payloads must be 2-D and in x's dtype (1-D operands and bit
casts into bf16 payloads fail neuronx-cc: "free_dims should have >= 1 indices", j365 / j373).

xprobe, torch MoE, block vs per-layer, rows > 0 (row 0 drift from carry's fp32 summation order: 0.0066 in j389):

| case | block 16 | block 2 |
|---|---|---|
| mix, R 2 | layer 0-2: 0.001-0.003, layer 62: 0.025, layer 63: 0.051 | wrong from layer 0 (0.79) |
| mix8, R 8 | layer 0-1: 0.001-0.003, layer 2: 0.079, layer 63: 0.33 | wrong from layer 0 (0.84) |
| without carry (j304 / j365) | ~1.0 from layer 0 | ~1.0 from layer 0 |

So carrying x through the collectives removes most of the error at block 16 (strong evidence for the "late read of a
collective's output" mechanism), but not all of it (R 8 grows from layer 2), and block 2 stays wrong from layer 0 even
though layer 0's FX code is the same in both (the difference must come from neuronx-cc scheduling / buffer
assignment; not observable without device profiles). Time box reached (lead): parked; C32 stays block=1.

## Minimal repro to build for the toolchain team (next step if the bug is picked up)

What j304 suggests is enough: one region, world 64 (or the smallest world that shows it), per "layer":
`h = rms(x.index_select(0, rows))`, a matmul, an `all_reduce` over a 16-rank group, then
`x = all_gather(reduce_scatter(x_partial))` (or `all_reduce(...).index_select(0, gsel)`); two such layers; R = 8 rows;
compare `h` of layer 1 with the same two layers in two regions. Debug options on main for whoever continues:
`block_trace`, `attn_dbg`, `attn_cur_kv`, `attn_kv_dep`, `attn0_split`, `fresh_a`, `place_gather`, `attn_ar_mode`
(`NeuronOps.OPTIONS`), and the decode_bench `xprobe` / `kvprobe` / `decode_rows` keys.
