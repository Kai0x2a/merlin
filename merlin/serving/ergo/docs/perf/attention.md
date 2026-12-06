# Attention kernel time table (device-measured)

Owner: attn agent. Source rows: `ergo/neuron/bench/data/attn_j10_raw.jsonl` (all fields) and `attn_j10.json` (compact,
for the simulator). Regenerate the tables with `python -m ergo.neuron.bench.attn_table <rows.jsonl>`.

**Provenance.** vibesys job j10 (task ergo-bringup, commit 02a718dc, 2026-12-02), `python -m
ergo.neuron.bench.bench_attn --grid first`: 16 workers, **one LNC2 core per chip** (no two timed kernels share a chip's
HBM), NRT device time per launch (`runtime.device_bench`: 3 warm + 20 timed, median), synthetic BF16 data, one kernel
per compiled region. Correctness on device (job j9): decode local/global and prefill local/global match the CPU
reference within 0.4 % rel err; KV writes exact, in place.

**What each op is (per rank = one LNC2 core, one layer).** Kernel shapes are per attention-TP rank: `tq` = Q heads on
the rank (TP8 -> 8, TP16 -> 4, TP32 -> 2, TP64 -> 1), one KV head per rank; `ctx` = KV tokens **on this rank**.
- `decode` = the whole fused decode block for B sequences x 1 token: QKV projection (8192 x (tq+2)*128), QK RMSNorm,
  RoPE (local), paged attention over the rank's pages, KV append, output projection (tq*128 x 8192; partial sum, the
  TP all-reduce is not included). Global = full context bucket `ctx` (rows at 94-100 % of the bucket); local = the
  512-token window (ring presented as 1024 slots).
- `prefill_attn` = attention core of one chunk of T tokens of one sequence over `prior` cached tokens + itself (causal),
  tq heads; local = window 512. Excludes QKV / o-proj / KV write (separate rows below).
- `kv_write` = scatter T tokens' K and V into pages; `prefill_qkv` = QKV + QK-norm + RoPE for T tokens (torch region);
  `o_proj` = [T, tq*128] x [tq*128, 8192] (torch region).

## Fitted model (weighted least squares, max relative residual in brackets)
- **Global decode block**: `t_ms = c0(tq) + 1.39 * B * ctx / 1e6` (KV read ~370 GB/s per core: 512 B per token per
  rank-layer); c0 = 0.084 (tq 8), 0.065 (tq 4), 0.052 (tq 1) ms. [<= 9 %]
- **Local decode block**: `t_ms = c0(tq) + 0.0021 * B`; c0 = 0.098 (tq 8), 0.076 (tq 4), 0.067 (tq 2), 0.056 (tq 1).
  [<= 25 %, small absolute]
- **Global prefill attention** (T queries, P prior tokens, per rank): `t_ms = 0.09 + k1(tq) * T * P / 1e9 +
  k2(tq) * T^2 / 2e9`; tq 8: k1 = 66.2, k2 = 41.6; tq 4: k1 = 34.5, k2 = 21.8; tq 1: k1 = 10.2, k2 = 13.8 (small-T
  overheads dominate at tq 1). ~62-66 TF/s at tq >= 4, T >= 4096 (vs ~145 TF/s for plain GEMMs on this core).
- **Local prefill attention**: ~0.29 ms per 1k tokens at tq 8 (0.15 at tq 4, 0.04 at tq 1), linear in T.
- **Prefill projections**: qkv ~0.24 ms per 1k tokens at tq 8 (~87 TF/s), o_proj ~0.12 ms/1k at tq 8 (~138 TF/s);
  kv_write ~0.022 ms per 1k tokens.

## Findings that matter for the layout
- Decode is **KV-bandwidth bound** on global layers: ~370 GB/s per core (about half of a chip's HBM bandwidth / 4
  cores). At AgentX C32 (32 sequences, mean 219k tokens) the 16 global layers read 16 x 32 x 219k x 4 KiB = 459 GB
  of KV per decode step: >= 19 ms per step even with the KV spread evenly over all 64 cores (CP or DP over the TP8
  KV-head groups). Concentrating a sequence's KV on 8 cores (plain TP8) makes it 8x worse. -> spread every long
  sequence's global KV over all 64 cores (CP8 x TP8, or balanced DP-attention), and the decode kernel's bandwidth
  efficiency is the first attention optimization target (2x headroom to chip/4).
- Q heads per rank barely matter for decode (tq 8 vs 1: same KV bytes); they matter ~linearly for prefill.
- Long-prefix prefill (AgentX: a few k new tokens on 100k+ cached) is compute bound: 4096 new tokens over a 200k
  prefix = 66.2 * 4096 * 200k / 1e9 ~ 54 ms per global layer at tq 8 on one core, i.e. ~0.87 s for 16 global layers
  on a TP8 group; context-parallel prefill over 8 groups -> ~0.11 s. Local layers are cheap (window 512).
- Local decode costs ~0.1-0.25 ms per layer x 48 layers: mostly the QKV / o-proj weight read (c0) at small B.

## Job j15 (commit a81a9c4c): loaded chips, context-parallel partial attention, attention-only decode
Rows: `ergo/neuron/bench/data/attn_j15_raw.jsonl`.

**4 cores per chip running the same kernel at once = the one-per-chip times** (<= 0.6 % apart): the attention kernels
are limited by each core's own DMA / compute, not by the chip's HBM (4 x 370 GB/s = 1.5 TB/s < the chip's ~2.9 TB/s).
The per-core tables above therefore hold for a fully loaded node.

| op | kind | B | ctx | T | solo ms (j10) | 4/chip loaded ms (median of 4) |
|---|---|---|---|---|---|---|
| decode | local | 32 | - | - | 0.166 | 0.169 |
| decode | global | 4 | 262144 | - | 1.590 | 1.594 |
| decode | global | 1 | 1048576 | - | 1.650 | 1.656 |
| decode | global | 32 | 65536 | - | 2.933 | 2.923 |
| decode | global | 32 | 262144 | - | 11.186 | 11.251 |
| prefill_attn | global | - | 131072 | 4096 | 35.887 | 35.899 |
| prefill_qkv | local | - | - | 4096 | 0.968 | 0.971 |

**Context-parallel partial attention** (`ops/attn_cp.decode_partial_kernel`: 8 Q heads of one KV group over this
rank's pages, returns unnormalised output + softmax max/sum; `merge` = LSE merge). Device check: c = 2 and c = 4
shards merged on the host match full attention (rel err 0.29 %, 0.30 %). Per-rank time (8 heads, `ctx` = tokens on
this rank, no projections) - the CP cost model is `cp_partial(B, ctx / c)` + the Q all-gather and the partial-output
exchange ([B, 8, 128] bf16 + 2 x [B, 8] fp32 per rank) + the merge:

| B | ctx/rank | ms |   | B | ctx/rank | ms |
|---|---|---|---|---|---|---|
| 1 | 16384 | 0.057 | | 16 | 16384 | 0.405 |
| 1 | 65536 | 0.128 | | 16 | 65536 | 1.428 |
| 1 | 262144 | 0.365 | | 16 | 262144 | 5.506 |
| 4 | 16384 | 0.134 | | 32 | 16384 | 0.791 |
| 4 | 65536 | 0.404 | | 32 | 65536 | 2.960 |
| 4 | 262144 | 1.525 | | 32 | 262144 | 11.677 |

Fit: `t_ms ~ 0.03 + 1.39 * B * ctx / 1e6` (same ~370 GB/s KV read). Compared with the fused decode block at the
same B / ctx, the projections + RoPE + KV append cost ~0.1 ms at B = 1, tq = 8 and vanish into the attention at large
B * ctx (B 32 x 64k: block 2.93 ms vs partial 2.96 ms).

Attention-only decode block (no o-proj, output to HBM): global B 1 / 8 / 32 at 64k = 0.180 / 0.845 / 2.977 ms; local
B 1 / 8 / 32 = 0.091 / 0.135 / 0.232 ms (local B 32 is *slower* than the full block's 0.166 ms: the [B, tq, D] HBM
output path; use the full block).

## nki-library main (7c9c531, 2026-11-30) vs 2.33: no difference (jobs j16 / j18)
17 shapes (global decode B 1-32 x 16k-1M, local decode B 1-64, prefill global/local) with the vendored main snapshot
(branch `exp/attn-nkimain`, `ERGO_NKILIB=main`, `NKI_ENABLE_TRACE_CACHE=0`): every time within 0.7 % of 2.33 (same
correctness). The main branch's attention_tkg changes do not touch these shapes; we stay on the image's 2.33.
(j16's own "main" half is invalid: the NKI trace cache keys on the wrapper's source and served the 2.33 kernels.)

## Device profiles (job j20, NTFF summary-json in `ergo/neuron/bench/data/devprof_j20/`; 2 calls each)
**Rule: no more NTFF device profiles on this host — they leak driver memory on their cores (j20 left /dev/neuron1
unusable until a reset). The capture script was removed; use region / device-time measurements only.**
- **Global decode block, B 32, ctx 64k, tq 8 (2.92 ms):** DMA active 55 % of the time, 99.9 % of the bytes on the
  *software* DGE (indirect page loads, descriptors built on GpSimd: 624k packets, ~3.6 KB average, GpSimd 27 % busy);
  TensorE 20 %, VectorE 14 %, ScalarE 4 %; MBU 32 %; the "activity 1" throttle (util limit 0.5) is active 60 % of the
  time. Nothing is saturated: the kernel is latency/descriptor bound on the paged K/V gather (K is transposed on load).
  Levers: K pages stored transposed ([128 d, 128 tok] per page) so no transposing DMA, fewer / larger descriptors
  (whole 32 KiB pages per descriptor, HWDGE where offsets allow), deeper prefetch. A 2x is plausible (chip/4 HBM
  bandwidth is ~725 GB/s per core and the measured loaded chip shows no HBM contention).
- **Prefill attention, T 4096 over 128k prior, tq 8 (35.9 ms):** ScalarE 61 %, VectorE 60 %, TensorE 56 % busy,
  2.2 GB of SBUF spill reload, "activity 0" throttle active 45 %. Balanced across engines (exp + online-softmax
  bookkeeping vs matmuls); gains need a restructured flash loop, not a knob.

## New long-context decode kernel `decode_gather` (jobs j30, j34, j36, j39; rows `attn_j3*_raw.jsonl`)
`ops/attn_decode_long.decode_gather_kernel`: split-K partial attention for global layers over the standard page layout.
One work item = 128 pages of one sequence x a token slice, gathered by **one indirect DMA per K / V (one page slice per
partition, 16-32 KiB rows)**; TensorE transposes K per token (8 per PSUM bank) for QK, P.V contracts over the pages.
Items alternate between the two LNC2 programs; the caller merges the program partials with `attn_cp.merge` (the same
merge as across CP ranks). Device-checked vs attn_ref: rel err 0.34-0.38 % (j34/j36).

**DMA-form probe (j30, one core, random 32 KiB pages):** page-per-partition gather (128 pages / DMA, SWDGE) 304 GB/s
at 512 pages, **525 GB/s at 2048**; one HWDGE DMA per page as 128 x 256 B rows: **78-85 GB/s**; 256 B token-row
gathers: 74-81 GB/s. So K stored transposed per page ([d, tok], to skip transposes) loses: its loads are 256 B rows.
The per-page K^T kernel (`decode_long_kernel`) is kept as a reference: 3.5-4.6x slower than decode_gather (j34).

**decode_gather vs nkilib attention_tkg partial (cp_partial), tq 8, per rank (j36, ms):**

| B | ctx/rank 16k | 32k | 64k | 128k | 256k |
|---|---|---|---|---|---|
| 1 | 0.072 (0.79x) | 0.073 | 0.100 (1.28x) | 0.162 | 0.275 (1.33x) |
| 4 | 0.134 (1.00x) | 0.203 | 0.310 (1.30x) | 0.545 | 0.979 (1.56x) |
| 8 | 0.235 | 0.367 (1.07x) | 0.587 | 1.055 | 1.898 |
| 16 | 0.445 (0.91x) | 0.725 | 1.155 (1.24x) | 2.024 | 3.745 (1.47x) |
| 32 | 0.942 (0.84x) | 1.427 | 2.306 (1.28x) | 4.103 (1.44x) | 7.865 (1.48x) |
| 64 | 1.862 (0.88x) | 2.812 | 4.603 (1.27x) | 8.335 | |

B 1: 512k 0.491 ms, 1M 0.901 ms (596 GB/s). Effective KV rate at >= 128k: 510-596 GB/s (= the gather ceiling), vs
~370 GB/s for nkilib. Small contexts (16-32k per rank) are not faster yet: ~58 us per 16k-token item vs ~30 us at
large contexts (per-item fixed cost); v3 (64-token items, 4-deep buffers, GpSimd left to the SWDGE) is queued (j41).

**Composed global-layer decode v2 (j39)** = torch QKV + QK-norm, `kv_write_kernel` append, `decode_gather`, merge,
torch o-proj in one region (`attn_decode_long.global_decode_layer`), vs the fused nkilib block (fallback, unchanged):

| B x ctx/rank | fused block ms | v2 ms | speedup |
|---|---|---|---|
| 1 x 64k | 0.181 | 0.188 | 0.96x |
| 1 x 256k | 0.474 | 0.361 | 1.31x |
| 1 x 1M | 1.652 | 0.992 | 1.66x |
| 4 x 256k | 1.593 | 1.096 | 1.45x |
| 8 x 128k | 1.577 | 1.200 | 1.31x |
| 16 x 64k | 1.586 | 1.350 | 1.17x |
| 32 x 64k | 2.923 | 2.543 | 1.15x |
| 32 x 256k | 11.194 | 8.517 | 1.31x |

Device check 0.30 % rel err (B 4 x 16k). The projections / merge / append in v2 cost ~0.1-0.25 ms over the bare
kernel; fusing them is the next step. Fit for the simulator (decode_gather, B * ctx >= 1M tokens):
`t_ms ~ 0.05 + 0.92 * B * ctx / 1e6` (~555 GB/s); below 64k per rank use the table.

## CP prefill partial (job j51) and composed decode v3 (job j53); rows `attn_j51_raw.jsonl`, `attn_j53_raw.jsonl`
**CP prefill** (`ops/attn_prefill_cp.py`: per rank, nkilib attention_segmented_cte in round-robin KV-parallel APC mode
over the rank's pages; host LSE merge). Device check: c 8 (prior 12.8k) and c 4 (prior 41k), T 2048, rel err 0.33 % /
0.29 %. Per-rank time (tq 8; every rank attends the whole chunk over its 1/c stripe, so this is the step time of the
CP group's attention for one chunk) vs the single-rank prefill_attn of j10:

| prior | T | 1 rank (j10) | c 2 | c 4 | c 8 | c 8 speedup |
|---|---|---|---|---|---|---|
| 128k | 2048 | 19.69 | 13.46 | 7.15 | 3.98 | 4.9x |
| 128k | 4096 | 35.89 | 24.70 | 13.52 | 7.94 | 4.5x |
| 512k | 2048 | 77.63 | 51.01 | 25.98 | 13.46 | 5.8x |
| 512k | 4096 | 141.20 | 91.41 | 46.93 | 24.67 | 5.7x |

Parallel efficiency 57-72 % at c 8 and ~75 % at c 2: the KV-parallel path runs ~1.45x slower per key than the plain
segmented kernel (APC mode disables compile-time tile pruning; the round-robin mask is computed per tile). Model:
`t_rank ~ 1.45 * prefill_attn(T, prior / c)` (j10 fit; matches the 12 rows within ~10 %). Collectives (Q all-gather 4-8 MB, partial exchange
8-16 MB per rank per chunk) not yet measured (64-rank probe waits for the device-1 reset).

**Composed global decode v3** (projections fused in nkilib's block via skip_attention, then kv_write + decode_gather +
merge + o-proj): device check 0.36 %; times ~= v2: B 1 x 64k 0.214 ms (v2 0.188, fused block 0.181), B 1 x 1M 0.999
(0.992), B 4 x 256k 1.070 (1.096), B 16 x 64k 1.297 (1.350), B 32 x 32k 1.648, B 32 x 64k 2.474 (2.543), B 32 x 256k
8.636 (8.517), B 8 x 128k 1.148 (1.200). The projection fusion buys ~3 % at B 16-32 and loses at B 1; the remaining
gap to the bare kernel is the separate launches inside the region (append, merge, o-proj).

## decode_gather v4: one finalize for all sequences (job j71; rows `attn_j71_raw.jsonl`)
Every sequence's softmax state lives in one [128, B*8] tile (memset once) and is finalized once per program (l sums
by 128-column transposes, one O^T and one m DMA). The per-sequence fixed cost was what kept 16-64k contexts at
or below nkilib. Device check B 20 x 17k: 0.36 %. Per rank, tq 8, ms (vs nkilib attention_tkg partial):

| B | 16k | 32k | 64k |
|---|---|---|---|
| 1 | 0.050 (1.14x) | 0.062 | 0.097 (1.32x) |
| 4 | 0.113 (1.19x) | 0.167 | 0.267 (1.51x) |
| 16 | 0.305 (1.33x) | 0.509 | 0.883 (1.62x) |
| 32 | 0.538 (1.47x) | 0.930 | 1.689 (1.75x) |
| 64 | 1.079 (1.51x) | 1.886 | 3.650 (1.61x) |

The sim's C32 shape (B 32 rows, ~27k per rank) is now ~0.8 ms per global layer per rank instead of ~1.25 ms.
Full grid with v4 (job j72, rows `attn_j72_raw.jsonl`; device checks 0.34 % / 0.38 %), ms per rank (vs nkilib):

| B | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|
| 1 | 0.051 (1.13x) | 0.062 | 0.097 (1.32x) | 0.152 | 0.262 (1.39x) | 0.478 | 0.898 |
| 2 | 0.072 | 0.107 | 0.155 | 0.264 | 0.481 | | |
| 4 | 0.114 (1.18x) | 0.165 | 0.266 (1.52x) | 0.476 | 0.907 (1.68x) | | |
| 8 | 0.169 | 0.277 (1.42x) | 0.467 | 0.910 | 1.747 | | |
| 16 | 0.303 (1.34x) | 0.495 | 0.893 (1.60x) | 1.768 | 3.631 (1.52x) | | |
| 32 | 0.535 (1.48x) | 0.926 | 1.680 (1.76x) | 3.670 (1.60x) | 7.672 (1.52x) | | |
| 64 | 1.080 (1.51x) | 1.899 | 3.674 (1.59x) | 7.677 | | | |

**Simulator model (decode_gather v4, global layer attention core per rank, tq 8): `t_ms ~ 0.03 + 0.91 * B * ctx /
1e6`** (~560 GB/s of KV; within ~10 % for B * ctx >= 256k tokens; use the table below that).

## Composed global decode with decode_gather v4 (job j78; rows `attn_j78_raw.jsonl`)
Whole global layer per rank (QKV + QK-norm, KV append, attention, merge, o-proj), ms; checks 0.30 % (v2) / 0.36 % (v3):

| B x ctx/rank | fused nkilib block | v2 (torch proj.) | v3 (nkilib proj.) | v2 speedup |
|---|---|---|---|---|
| 1 x 64k | 0.180 | 0.179 | 0.214 | 1.00x |
| 1 x 1M | 1.655 | 0.979 | 0.999 | 1.69x |
| 4 x 256k | 1.588 | 1.012 | 1.009 | 1.57x |
| 8 x 32k | 0.451 | 0.401 | 0.400 | 1.12x |
| 16 x 64k | 1.586 | 1.130 | 1.088 | 1.40x |
| 32 x 32k | 1.500 | 1.109 | 1.119 | 1.35x |
| 32 x 64k | 2.922 | 2.012 | 1.974 | 1.45x |
| 32 x 256k | 11.265 | 8.017 | 8.174 | 1.41x |
| 64 x 16k | 1.539 | 1.271 | 1.276 | 1.21x |

**Use v2 (`global_decode_layer`) for global layers** (v3 is no faster); the fused block stays the fallback and the
better choice only at B 1 with <= 64k per rank. Simulator: global layer ~= decode_gather time + ~0.1-0.2 ms.

**Local decode c0 variants (j78):** `transposed_out` and `transposed_in + transposed_out` are 3-10 % *slower* than the
plain fused block at B 1-32 (0.092 / 0.109 / 0.128 / 0.169 ms at B 1 / 4 / 8 / 32). The local layer's ~0.09 ms floor
is the QKV + o-proj weight stream (38 MB at tq 8, ~400 GB/s); no cheap layout knob moves it.

## KV-parallel overhead isolated (job j81 part 2; rows `j81_attn_kvp.jsonl`)
CP prefill kernel at c 1 (KV-parallel APC mode, one rank holding everything) == the c 8 per-rank time at the same
per-rank prior (16k: 4.02 vs 4.01 ms; 64k: 13.57 vs 13.56 ms at T 2048), while the plain segmented kernel at the same
prior takes 2.78 / 10.03 ms (T 4096: 5.22 / 18.33 vs 7.99 / 24.79). So CP itself costs nothing extra: the 1.35-1.45x is
nkilib's KV-parallel APC code path. Fix (next): run the fully visible prior pages through the plain kernel path
(the round-robin mapping only matters for the chunk's own pages) and merge.

## Collectives for CP / TP layouts (jobs j75, j81, j85)
Valid rank maps and per-collective costs: docs/INTERFACES.md, "Rank maps for collectives". CP decode traffic per global
layer at TP8 x CP8 (Q all-gather ~16-64 KB, partial exchange all-to-all ~128 KB) is ~12-25 us per collective on the
chip-pair CP groups.

## Host KV tier bandwidth (jobs j87, j91; rows `j87_*`, `j91_*` in ergo/neuron/bench/data)
Pages of 32 KiB (one layer x one KV head) moved by `kv_pages.page_gather_kernel` + `tensor.cpu()` (HBM -> host) and
`tensor.to(device)` + `page_scatter_kernel` (host -> HBM), 168 MiB per core x 5 reps, host memory **not pinned**
(pin_memory is unavailable on the lite runtime). j91 starts every worker's loops at one wall-clock instant;
aggregate = bytes / (last end - first start):

| scope | HBM -> host | host -> HBM |
|---|---|---|
| 1 core alone (j87, unsynchronised) | 2.2 GB/s (4.3 at 16 MiB) | 12-13 GB/s |
| 4 cores of one chip (j91) | 4.6 GB/s per chip | 13.6 GB/s per chip |
| all 64 cores (j91) | **24.4 GB/s total = 1.5 GB/s per chip** | **98.5 GB/s total = 6.2 GB/s per chip** |

The gather / scatter kernels are negligible (~1 ms per 168 MiB); the host copies dominate and do not scale across
the node (shared host path). An 11 GB striped reload therefore takes ~0.11 s and an 11 GB offload ~0.45 s, not the
10-25 GB/s per chip the sim assumed. Levers (not tried): pinned or runtime-registered host buffers, fewer and
larger transfers (several layers per copy), copying from a subset of processes, and overlapping with compute.

## CP prefill v2: flat local keys + plain attention_cte with per-query bounds (job j97; rows `j97_attn_cpf.jsonl`)
`ops/attn_prefill_cp.prefill_cp_flat_kernel`: a rank gathers its pages (prefix + chunk, global order) into contiguous
K / V (`kv_pages.page_gather_kernel`), then nkilib `attention_cte` (causal_mask off, q pre-scaled) with per-query
bounds [0, n_local(position)) - exact, since a rank's visible keys are a prefix of its local list; host LSE merge
(`merge_flat`). No KV-parallel code path. Device checks: c 8 / c 4 merged vs ref, 0.28 % / 0.33 %. Per-rank time
including both page gathers, tq 8, ms:

| prior | T | 1 rank (j10) | v1 c 8 | **v2 c 2** | **v2 c 4** | **v2 c 8** |
|---|---|---|---|---|---|---|
| 128k | 2048 | 19.69 | 4.01 | 8.34 | | 2.29 |
| 128k | 4096 | 35.89 | 7.98 | 15.85 | | 4.25 |
| 512k | 2048 | 77.63 | 13.56 | | 16.30 | 8.31 |
| 512k | 4096 | 141.20 | 24.85 | | 30.77 | 15.56 |

v2 at c 1: 16k x 2048 2.42 ms, 64k x 2048 8.42, 64k x 4096 16.26 (plain segmented: 2.78 / 10.03 / 18.33; v1: 4.02 /
13.57 / 24.79). So v2 is 1.6-1.9x faster than v1 and ~15 % faster than the segmented kernel itself (the bounded
cte path streams the flat keys better than page segments). c 8 is 9.1-9.3x faster than one rank at 512k.
Simulator model: `t_rank_ms ~ 0.2 + 0.06 * T * (prior / c) / 1e6` at tq 8 (e.g. 2048 x 64k -> 8.2 ms; within ~10 %).

## Where the composed v2 global decode layer spends its overhead (job j98; rows `j98_attn_v2parts.jsonl`)
Separate regions, tq 8, ms at B 1 / 8 / 32 / 64: head (QKV matmul + QK RMSNorm + q^T / padded K,V layouts) 0.058 /
0.074 / 0.081 / 0.085; append (kv_write, 128 rows) 0.018 at every B; tail (2-program LSE merge + o-proj) 0.052 / 0.053
/ 0.061 / 0.088. Sum 0.13-0.19 ms = the v2 layer minus the bare decode_gather kernel (j78 vs j72). The floor is the
38 MB of W_qkv + W_out per rank-layer (~70 us at ~550 GB/s); a fused kernel (QKV -> gather -> in-kernel merge ->
o-proj, weights prefetched under the attention) could save ~0.06-0.12 ms per global layer (~1-2 ms per decode step).

## Global-decode megakernel (jobs j107, j109; rows `j107_attn_mega.jsonl`, `j109_attn_mega_small_b.jsonl`)
`ops/attn_decode_mega.global_decode_mega_kernel`: one NKI kernel per global layer (QKV + QK-norm + KV append +
decode_gather attention + sendrecv merge of the 2 programs + o-proj; both programs compute the QKV, each computes
half the o-proj columns). Device checks: B 1 / 3 / 4 / 32, tq 8 and tq 1: 0.31 % rel err, K exact to bf16. Per rank,
ms, vs the composed v2 region (torch QKV + kv_write + gather + torch merge + o-proj; also a single launch):

| B x ctx/rank | megakernel | v2 | v2 / mega |
|---|---|---|---|
| 1 x 16k | 0.193 | | |
| 1 x 64k | 0.238 | 0.177 | 0.74 |
| 1 x 1M | 1.028 | 0.978 | 0.95 |
| 2 x 256k | 0.610 | 0.595 | 0.97 |
| 4 x 256k | 1.022 | 1.015 | 0.99 |
| 8 x 32k | 0.401 | 0.402 | 1.00 |
| 16 x 64k | 1.018 | 1.093 | 1.07 |
| 32 x 32k | 1.008 | 1.112 | 1.10 |
| 32 x 64k | 1.927 | 1.913 | 0.99 |
| 32 x 256k | 7.414 | 8.069 | 1.09 |
| 64 x 16k | 1.032 | 1.231 | 1.19 |

tq 4 / 2 / 1 at B 32 x 32k: 0.969 / 0.877 / 0.937 ms. The megakernel wins 7-19 % at B >= 16 (the C32 shapes) and
loses at B <= 2 (both programs stream the full W_qkv and the phases do not overlap). Both forms are one launch; use the
megakernel for B >= 8 and the v2 region (or the fused nkilib block at <= 64k) for B <= 4.

## Collectives fused into decode regions (jobs j111, j118, j129, j133; rows `j1{11,18,29,33}_*.jsonl`)
64 ranks, v1 maps (TP16 = 16 consecutive cores, CP4 = stride 16, ETP8 = chip pair j / j+8), bench
`ergo/neuron/bench/bench_fused_coll.py` (stacks of L layers per region; "pipe" = steady state, 20 back-to-back calls
with bounded in-flight depth, per layer = region time / L). Layer bodies: local = fused nkilib block (tq 4) + TP16
all-reduce [B, 8192] bf16; global = decode_gather over 64k/rank (tq 4) + CP4 all-gather of the partials + merge +
o-proj + TP16 all-reduce; MoE C32 = EP decode kernel (T 32, 4 local experts, I 4096) + world-64 reduce-scatter of the
fp32 partial by columns; MoE C1 = EP kernel (T 1, I 512) + ETP8 all-reduce.

Steady-state ms per layer:

| case | compute only (L 16) | split: every op its own region (L 4) | one region, L 4 | one region, L 16 | collective cost in one region (L 16) |
|---|---|---|---|---|---|
| local B 1 | 0.086 | 1.011 | 0.308 | 0.224 | 0.14 |
| local B 8 | 0.117 | 1.572 | 0.405 | 0.180 | 0.06 |
| global B 1 (CP4 + TP16) | 0.154 | 5.822 | 1.392 | 0.634 | 0.48 |
| global B 8 | 0.585 | 8.630 | 1.170 | 0.963 | 0.38 |
| MoE C32 (world RS 1 MB) | 0.755 | 2.203 | 1.559 | 1.135 | 0.38 |
| MoE C1 (ETP8 AR) | 0.132 | 1.504 | 1.004 | 0.245 | 0.11 |

NKI in-kernel collectives (nki.collectives all_reduce in its own NKI kernel inside the region) are *worse* than the
torch functional collective in the same region (local B 1: 0.71 vs 0.31 ms per layer at L 4). Barrier-synced (j118):
a collective-bearing region pays ~10 ms (TP16 / TP8) to ~20-40 ms (world) once per launch, from cross-rank launch skew;
each further collective inside the region costs ~5-60 us. Fitting `a + b / L` per case (L 4 and 16): local B 1
a = 0.12 ms per all-reduce, b = 0.25 ms per region; global B 1 a = 0.27, b = 3.3; MoE C32 a = 0.28, b = 1.5; MoE C1
a ~ 0, b = 3.5.

**Conclusion:** the lever is the number of collective-bearing regions per step, not fusing the collective into a kernel.
Keep every collective inside the layer's region (3-10x vs split) and put as many layers as possible into one region:
with a whole-step region the C1 collectives come to roughly 48 x 0.12 + 16 x 0.27 + 63 x ~0.03 ~ 12 ms (vs ~5x that
with one region per layer and ~10-30x with split regions).

### Whole-step-shaped region (jobs j137, j141; rows `j137_step.jsonl`)
One compiled region = a 64-layer decode step on the v1 maps: 48 local layers (fused block, tq 4, + TP16 all-reduce)
and 16 global layers (decode_gather over 64k/rank + CP4 all-gather merge + o-proj + TP16 all-reduce), each followed
by the EP MoE kernel and its combine (synthetic FP8 experts). Steady state, ms per step:

| shape | compute only | with all collectives in the region | collectives per step |
|---|---|---|---|
| C1 (B 1; MoE: I 512 shard + ETP8 all-reduce) | 12.4 | 20.7 (37.3 barrier-synced) | **8.3** |
| C32 (8 sequences per TP16 group; MoE: 32 tokens, all-gather + world RS) | 60.8 | not measured | (est. below) |

C1 confirms the per-layer fit (predicted ~12 ms; measured 8.3 ms, i.e. ~65 us per collective on average once the whole
step is one region). The C32 "with collectives" region failed twice at trace time: the EP kernel's output shape is
inferred wrongly when its token input comes from an in-region all-gather (open; the C32 per-layer rows above hold:
in-region collective cost ~0.06 ms per local layer, ~0.38 per global layer and ~0.38 per MoE combine at L 16, an upper
bound since L 16 still carries part of the per-region cost).

## Attention share of a C32 cold-prefill chunk (job j171; rows `j171_prefill_c32.jsonl`)
v1cp-c32 (TP16 -> tq 4 per rank, global layers CP4, local keys = prior / 4). Single chip, device ms per rank:

| op | T 1024 | T 4096 |
|---|---|---|
| global flat CP prefill (page gathers + attention_cte with bounds), local keys 0 / 8k / 32k / 64k / 128k / 256k | 0.11 / 0.42 / 1.29 / 2.46 / 4.81 / 9.47 | 0.60 / 1.56 / 4.44 / 8.22 / 15.8 / 31.0 |
| local window prefill (512) | 0.21 | 0.62 |
| QKV + QK-norm + RoPE (torch) | 0.16 | 0.62 |
| o-proj | 0.085 | 0.26 |

One flat call over 2048 local pages (256k keys) loads and runs in isolation (the engine caps calls at 256 pages
after j153's full-model "Allocation Failure"; 1024-2048 is worth a full-model try).

**Attention per chunk, all 64 layers** (16 global + 48 local + projections): T 1024: prior 0 ~28 ms, 100k ~42 ms,
300k ~71 ms, 1M ~170 ms. T 4096: ~170 ms at a 157k mean prior (the same per token). j169's cold prefill took ~2.0 s
per 1024-token chunk (315k tokens in 610 s), so attention is **2-3 % of the chunk (up to ~8 % at 1M)**: attention
kernel speedups can buy at most that. The rest is region structure (collective-bearing regions per layer, j118/j129:
~1-10 ms each at 64 ranks) and the MoE path; prefill chunk 4096 (4x fewer regions per token) and multi-layer prefill
regions are the levers (scaffold's prefill_bench, block_prefill=16).

## Decode attention on the v1cp CP4 layouts + engine2's TP16-pair KV split (job j178; rows `j178_*.jsonl`)
Per rank, one global layer, device ms (decode_gather; per-rank key lists are bucketed to 16k-token folds):

| rows (Bt = 4 groups x B) | H | keys per rank 16k | 32k | 64k | 128k | 256k |
|---|---|---|---|---|---|---|
| 32 (C32, B 8) | 4 | 0.49-0.52 | 0.84 | 1.75 | 3.54 | 7.81 |
| 4 (C1; 1 real row) | 4 | 0.10 | | 0.26 | | 0.90 |
| 128 (B 32) | 4 | 1.86 | | 8.07 | | 35.9 |

Fit at 32 rows: ~0.93 ms per M (row x bucketed key) = ~550 GB/s. Per group: QKV head 0.051 / 0.076 ms (B 1 / 8),
merge + o-proj tail 0.035 / 0.038; local fused block tq 4: 0.068 / 0.102 ms (B 1 / 8).

**KV split over the TP16 pair (H 8 over half the stripe vs H 4 over the stripe), same rows:**

| context | Bt 32: today / split | Bt 128: today / split |
|---|---|---|
| 64k (16k vs 8k per rank) | 0.515 / 0.541 (no gain: the 16k fold) | 1.86 / 2.23 (worse) |
| 256k (64k vs 32k) | 1.745 / 0.922 (1.89x) | 8.07 / 4.17 (1.94x) |
| 1M (256k vs 128k) | 7.81 / 3.66 (2.13x) | 35.9 / 17.5 (2.05x) |

Pair all-gather (adjacent cores, in-region slope): 7.3-8.2 us at 4-130 KB, 20 us at 1 MB.

**Decode-step attention share.** C32 (32 rows at the AgentX mean of 219k = 55k keys per rank): ~1.5 ms + head / tail
~0.11 ms per global layer -> ~26 ms per step for 16 layers, + local 48 x 0.10 = 4.9 ms: ~31 ms of attention (vs the
sim v4 rows 4.5-6.6 global + 6.7 local / proj: the sim's global row is 4-5x low for 32 resident rows at 219k; it
matches ~6-8 rows). C1 (4 gathered rows, 1 real): 0.26-0.90 ms per global layer at 219k-1M + local 3.3 ms ->
~9-18 ms per token (sim: global 1.0 + local / proj 6.7).

## Per-row runtime fold count `decode_gather_dyn` (jobs j182, j187-j197; rows `j182_dyn_static.jsonl`, `j19{2,4,7}_*`)
Static `decode_gather` runs every row for the bucket's fold count (bucket = the longest row, in 16k-key folds), so a
mixed-length batch pays the longest row on every row. `decode_gather_dyn` runs a `fori_loop` per row over only that
row's folds (trip count from lens, on chip). Device check rel 2.9e-3 / 4.2e-4 (U 2 / U 1).

Per rank, one global layer, device ms. C32 = the AgentX main-turn length mix (32 rows; p50 254k, p90 651k, max 883k):
CP4 = keys / 4 at H 4, split = engine2's TP16-pair KV split (keys / 8, H 8). C1 = 4 gathered rows, 1 real.

| case | static (j182) | dyn U=1 (j194) | dyn U=2 (j197) | dyn / static |
|---|---|---|---|---|
| C32 CP4 (2.59 M row keys, bucket 7.34 M) | 5.346 | **4.140** | 4.010 | 0.77 (0.75) |
| C32 split | **2.715** | 2.898 | 2.969 | 1.07 |
| C1 64k (16k per rank) | **0.104** | 0.130 | 0.200 | 1.25 |
| C1 split 64k | **0.111** | 0.139 | 0.208 | 1.25 |
| C1 256k | 0.236 | **0.171** | 0.231 | 0.72 |
| C1 split 256k | 0.157 | **0.140** | 0.209 | 0.89 |
| C1 1M | 0.782 | **0.404** | 0.436 | 0.52 |
| C1 split 1M | 0.450 | **0.264** | 0.307 | 0.59 |

Cost model (fits all 8 cases within ~8 %; `attn_decode_long.decode_gather_cost_ms`, `prefer_dyn`):
- static = 0.05 + 0.0227 x (bucket folds per program);
- dyn U=1 = 0.02 + 0.017 per row (one loop launch) + 0.039 per iteration (ceil(folds_b / 2) per row).

At the AgentX mix dyn runs 2.33x fewer iterations than static's bucket folds (96 vs 224 per program), but a dyn
iteration costs 1.7x a static fold. U=2 (both folds' gathers issued before compute) barely helps (4.14 -> 4.01 ms)
and adds a remainder loop per row (+17 us each), so the cost is not missing gather / compute overlap. It is the
per-iteration loop machinery (barrier + DMA drain + the page-id read before the gathers). That's the remaining 1.8x
at the AgentX mix if it can be removed.

**Per decode step (16 global layers, best of static / dyn per batch):**
- C32, CP4 (today's layout): 85.5 -> **66.2 ms** of global attention per step (**-19.3 ms**).
- C32, split: static stays best (43.4 ms).
- C1: -1.0 ms per token at 256k, **-6.0 ms at 1M**; 64k keeps static.

Device lessons (j187-j192):
- iota steps must fit int16;
- a `fori_loop`'s per-iteration barrier spans the LNC2 program pair, so unequal trip counts per program hang (NRT
  status 5); `get_verified_program_sharding_info` kernels must give both programs the same count (program 1's extra
  iteration of an odd fold count reads a -1 pad row);
- the NKI trace cache keys on the kernel function's own source, not its helpers: run A/B jobs with
  `NKI_ENABLE_TRACE_CACHE=0`.

## FP8 global KV in decode_gather / decode_gather_dyn (jobs j199, j201, j203; rows `j20{1,3}_fp8*.jsonl`)
Format: docs/INTERFACES.md "FP8 global KV" (E4M3 pages, |x| <= 240, + per-token fp32 scales Ks / Vs [P, 128];
engine2 quantizes on write). Device checks vs the dequantized reference: rel 2.0e-3 (static) / 3.4e-3 (dyn), on
both K paths. Engine2's CPU study on the real checkpoint gives FP8 KV 2.2-2.7 % attention-output error per global
layer (bf16 KV 0.2 %), so the quality gates decide.

K paths:
- FP8 PE transposes must write PSUM with an element step of 2 (j199 failed the BIR verifier).
- `kt="psum2"` (FP8 transposes into every other byte of a [D, 2 x 8 x 128] PSUM tile) beats `kt="cast"` (the gather
  DMA converts FP8 -> bf16, as nkilib's FP8 path).
- V stays FP8 (fp8 x bf16 P.V).

Per rank, one global layer, device ms (bf16 TOK 64: j182 / j194 / j178):

| case | bf16 | FP8 TOK 64 psum2 | FP8 TOK 128 psum2 | best FP8 / bf16 |
|---|---|---|---|---|
| C32 AgentX mix CP4, static | 5.346 | 6.356 | 5.569 | 1.04 |
| C32 AgentX mix CP4, dyn | 4.140 | 4.529 | 4.460 | 1.08 |
| C32 split, static / dyn | 2.715 / 2.898 | 3.503 / 3.262 | 3.821 / 3.170 | 1.09 (dyn) |
| C1 1M, static / dyn | 0.782 / 0.404 | 0.900 / 0.414 | 0.788 / 0.436 | 1.01 / 1.02 |
| C1 256k, static / dyn | 0.236 / 0.171 | 0.263 / 0.168 | 0.248 / 0.174 | 1.05 / 0.98 |
| 32 rows x 64k keys, static | 1.745 | 1.814 | 1.571 | **0.90** |
| 32 rows x 256k keys, static | 7.81 | 8.105 | 6.743 | **0.86** |

**Halving the KV bytes does not halve decode time: decode_gather is not HBM-byte bound.**
- TOK 128 restores 16 KiB per gather descriptor (a whole FP8 page) and halves the scale descriptors per key. It gains
  only 10-14 % on uniform rows, so the descriptor rate is not the limit either.
- The per-fold time tracks the ~384 small TensorE instructions per 128-page fold and program: 128 K transposes, plus
  128 QK and 128 P.V matmuls with N = H. At ~60 ns each that is the measured ~23 us per fold.
- FP8 KV therefore buys capacity (1.94x tokens per HBM byte), not decode speed, with this kernel structure.
- Toward ~0.5x needs fewer, larger TensorE ops: q stationary and K moving (N = 512 keys per matmul: 4x fewer QK ops),
  K transposes moved off TensorE (DMA transpose of the bf16 view of FP8 pairs, nkilib's `fp8_dpair`), and P.V over
  4 tokens per op.
- Use FP8 with dyn + psum2 at TOK 64, which is within 0.98-1.09x of bf16. Static uniform batches gain 10-14 % at TOK
  128 (knob `TOK`).

## Local decode attention core: torch vs NKI (job j256; rows `j256_local_core.jsonl`)
Engine option `local_attn=nki` (ops/attn_local.py) vs attn_body's torch local decode attention core (window gather +
masked softmax + P.V), each alone in a compiled region, per rank and local layer (tq 4, kvh 1, window 512 slots):

| rows | torch (device) | NKI | NKI rel err vs fp32 | torch rel err vs fp32 |
|---|---|---|---|---|
| C1 (B 1) | **0.036 ms** | 0.053 ms | 9e-7 | 2.2e-3 |
| C32 (B 8 per group) | **0.073 ms** | 0.091 ms | 9e-7 | 2.3e-3 |

- The NKI core is exact (fp32 math on the bf16 K / V, like the CPU torch path) but not faster.
- The core is at most ~2-3.5 ms of a block16 decode step (48 local layers), so `local_attn` stays "torch".
- j234's ~1.1 ms per local layer is the block=1 configuration (one region per layer: launch / sync floor; MoE
  shows 1.66 ms per layer there vs ~0.5 inside blocks), not the attention core.
- Bench-only `local_attn=skip` drops the local decode layers in a block step. block16 with vs without it bounds what
  a fused local block (nkilib attention_block_tkg, 0.07-0.10 ms per layer in j178) could save.

## Local decode layers' share of a block16 step and the fused local block (job j280; `j280_local_skip_decode_bench.json`)
Full model, decode_bench, block16, cp_fixed_pages 2048, NKI MoE decode, ctx 8k: today vs `local_attn=skip` (bench
only: the 48 local decode layers' attention dropped):

| case | step ms today | skip | bound |
|---|---|---|---|
| C1 (B 1) | 50.46 (synced 57.5) | 39.47 (43.5) | **11.0 ms (synced 14.0)** = 0.23-0.29 ms per local layer |
| C32 (B 8 x 4 groups) | 94.37 | 93.70 | 0.7 ms |

At C1 a local decode layer costs ~0.23-0.29 ms, of which the attention core is 0.036 ms (j256). The rest is attn_body's
chain of small ops: row select + RMSNorm, QKV, Q / K norms, interleaved RoPE, two KV index_copy, o-proj, all-reduce,
a_out write. `local_attn=fused` replaces all of it except the input norm, the all-reduce and the a_out write with one
nkilib `attention_block_tkg` call per layer (~0.07 ms in j178). Expected **~7-9 ms per C1 step** (device check pending,
engine2's loads).
- Interleaved RoPE in-kernel (`rope_contiguous_layout=False`): no weight permutation, the K cache layout and the
  prefill path unchanged.
- The kernel writes the new token's K / V into the engine's pool slot (aliased outputs: functionalized in-place
  updates).
- Simulator: within 0.38-0.50 % of attn_body's exact math, output and written K / V. Multi-rank CPU engine: every
  call within 0.62 %.
- graph_keys_cpu: IDENTICAL on 8 ranks; the block compiles in-region with neuronx-cc.
- Tokens of the tiny random CPU model drift after 5-18 steps (bf16 q / k / P inside the block): the device fr / tf
  gates decide quality.

Device so far:
- **j309** (full model, block16, 8k, 1-row C1 launches): C1 -2.2 ms per step (65.2 -> 62.9), C32 +3.3 ms.
- **j315 / j316** (1 core, 8 chained local decode layers per region, real dims; ms per layer):

| launch rows | torch | fused | fused, prep once per region | fusedn |
|---|---|---|---|---|
| 1 | 0.351 | 0.380 | 0.382 | 0.379 |
| 1 padded to 2 / 4 / 8 (MIN_B) | | | 0.391 / 0.393 / 0.412 | |
| 2 / 4 | | | 0.116 / 0.118 | |
| 8 | (2.43, not representative of the engine) | 0.133 | 0.133 | 0.131 |

- A 1-row region carries a fixed ~0.27 ms per layer that padding inside the wrapper does not remove. Real 2-8 row
  launches run the fused block at 0.12-0.13 ms per layer.
- Since scaffold's 67a541a, C1 runs its decode attention launches at 8 rows (ERGO_DECODE_ROWS), so the 8-row number
  applies to C1 today. engine2's j318 measures fused vs torch at that config (main 055f0ae: C1 block16, C32 block1).
- ERGO_FUSED_MIN_B stays 1.
- **j322** (engine2, full model, C1 B1 at 8k, block16, two samples each; host launch ~10-11 ms):

| C1 config | torch | local_attn=fused | change |
|---|---|---|---|
| rows-8 (attention and MoE at 8 rows) | 60.3 / 60.8 | 56.6 / 56.8 | **-3.9 ms** |
| MoE 1 row + attention 8 rows | 51.1 / 50.9 | 47.7 / 47.9 | **-3.2 ms** |

  - C32 B8x4, per-layer regions: torch 163.9 vs fused 162.2 ms (neutral); attn_local_dec per region 1.163 -> 1.004 ms.
  - C1 service (split + fused + GATE_PRE): full fr gate passed (A 0 / B 2 / C 16), prefix same_text true, B1 decode
    p50 47.0 / p90 49.0 ms.
  - In-region the fused block is ~0.13 ms vs ~0.2 ms for torch per local layer: ~3.5 ms per C1 step, below the 5-7
    ms estimate.
  - `local_attn=fused` becomes the C1 default (scaffold's profile).
  - Remaining levers: the 8-row launch carries 7 padding rows at C1 (2-row launches run at 0.116 ms in j316); the
    global layers' QKV / o-proj chain (cp_attn) is untouched.

## DSPARK verify steps: local_attn fused_v (engine2's j348; `verify_local` A/B)
`fused_v` (main 766d530): a verify launch's own rows' K / V in torch -> all-gather over attn_dp -> the gathered
write of all S tokens -> the nkilib block without its own write. `fused_t` is the torch path on the transposed
weights. C1 B1, S = 4, interleaved x2, main 0926c3a, verify step ms:

| verify_local | 8k | 128k |
|---|---|---|
| fused_t | 66.5 / 67.0 | 69.9 / 70.1 |
| fused_v | 66.2 / 66.9 | 74.8 (contaminated) / 69.8 |

- No measurable gain (<= ~0.5 ms; per-region block16 times noisy).
- What fused_v removes is only the attention core part of the torch chain. Both paths keep the per-layer all-gather
  of the S tokens' K / V + two pool writes, and fused_v keeps a torch prefix (K / V projection from a strided column
  slice of the transposed wqkv, k-norm, interleaved RoPE) before the kernel recomputes QKV.
- Kept as the gated default (DSPARK service passes; 3.25 tokens accepted per verify step). The next lever would be
  the shared gathered-write machinery, not the kernel.

## DSPARK drafter ring attention (ops/attn_draft.ring_attn; dspark's j349 / j351 / j353 / j355)
One static NKI kernel per draft layer replaces prop_layers' torch einsums (N 3 tokens x gq 4 heads, kvh 1, D 128):
- The kt=1 K ring tiles are the TensorE stationaries as stored (no transposes).
- The ring is processed in chunks sized to one PSUM bank (41 tiles at Q 12), with the online softmax across chunks;
  the block's own keys form a causal tile of the last chunk.
- The mask comes from the stored positions in-kernel.
Synthetic drafter, 64 ranks, queued device ms per step:

| window | fused drafter | 5 layers | 5 layers, no collectives | check vs CPU einsums |
|---|---|---|---|---|
| 4096, torch einsums (j349) | 5.16 | 4.14 | 3.38 | |
| 4096 | 2.81 | 2.00 | 1.14 | drafts identical on all ranks |
| 8192 | 2.74-2.80 | 1.96-2.08 | 1.13-1.20 | identical |
| 16384 | 3.16 | 1.97 | 1.24 | identical |
| 32768 (trained) | 3.23 | 2.18 | 1.24 | identical |

- x rel 0.022-0.029, the torch path's level.
- The full trained window costs ~0.1 ms of layer time over 4096 and ~0.4 ms of drafter time.
- dspark moves the drafter default to 32768: +5.9 % tokens per verify step on long contexts for ~0.7 % of the step.

## Global (CP) decode layers' share and the QKV / o-proj ends (engine2's j326, `cp_stub`)
C1 profile config (local_attn fused, MoE 1 row / attention 8 rows, GATE_PRE), full model, two samples each, step ms.
`proj` = zero QKV / o-proj ends (the collectives, kernel and merge still run); `all` = no global decode attention.

| case | none | proj | all | proj bound | global layers total |
|---|---|---|---|---|---|
| C1 B1, 8k, block16 | 46.67 / 46.52 | 45.34 / 44.60 | 41.33 / 40.62 | ~1.6 ms | ~5.6 ms |
| C1 B1, 128k, block16 | 47.12 / 46.66 | 44.87 / 44.25 | 41.87 / 41.48 | ~2.3 ms | ~5.2 ms |
| C32 B8x4, 8k, per-layer rows-8 torch | 155.4 | 151.0 | 123.5 | ~4.4 ms | ~32 ms |

- The global layers cost ~5.5 ms of a ~47 ms C1 step, almost flat from 8k to 128k: decode_gather_dyn's per-row folds
  keep long context cheap at 1 row.
- Fusing the two ends would still read ~21 MB of weights per layer (~50 us; ~0.8 ms over 16 layers), so the
  realistic gain is ~1 ms at C1 and ~3.5 ms at C32 (both ~2 % of the step).
- At C32 the global layers' ~32 ms is mostly CP region floors + collectives (engine2's area), not the projection
  ends.

## C32 prefill: the non-MoE share and the top cut (j296 regions, j171 / j360 kernels; 2026-12-05)
**Measured (engine2's j296, main then):** nki2 per-layer SP prefill, 4 x 1024 rows, prior 8k. Per step, synced region
ms (1238 total; step 1130 unsynced):

| region | calls | median | total | share |
|---|---|---|---|---|
| MoE (nki2) | 63 | 13.80 | 894.5 | 72 % |
| local attention prefill | 48 | 2.93 | 140.3 | 11 % |
| CP out (exchange, merge, o-proj, all-reduce) | 16 | 4.93 | 79.8 | 6.4 % |
| CP chunk (flat kernel, one per source group x 256-page chunk) | 64 | 0.81 | 58.2 | 4.7 % |
| embed | 1 | 29.96 | 30.0 | 2.4 % |
| CP qkv | 16 | 1.75 | 28.5 | 2.3 % |
| dense + head | 2 | | 6.8 | 0.5 % |

**One local layer's prefill compute (j360, 1 core, real dims, collectives stubbed):**

| T (piece rows) | attn_body full | all but the core | torch core (diff) | NKI local prefill kernel |
|---|---|---|---|---|
| 1024 | 0.865 | 0.455 | ~0.41 | 0.211 |
| 4096 | 8.27 | 1.75 | ~6.5 | 0.617 |

- At 1024-row pieces, the local region's 2.93 ms is ~0.9 ms compute and ~2 ms collectives + region floor: the
  o-proj all-reduce of [1024, 8192] fp32 (~32 MB, ~0.7 ms), the SP K/V all-gather, the launch.
- An NKI local core would save only ~0.2 ms x 48 = ~10 ms per step here. It becomes worth ~280 ms per step if the
  pieces grow to 4096 rows (S = 8192 keys in torch fp32).

**CP global prefill at long priors (projected from j171 + j296; AgentX contexts p50 254k):**
- Per global layer a rank runs one region per (source group x 256-page key chunk).
- Calls per layer: 4 at 8k, 12 at 300k, 32 at 1M.
- Per call: compute (j171, T 1024: 1.29 ms at 32k local keys) + ~0.6 ms region floor (j296: 0.81 per call at ~0.2 ms
  compute).

| prior | CP chunk per step | step (MoE unchanged) | CP chunk share |
|---|---|---|---|
| 8k | 58 ms (measured) | 1238 | 5 % |
| 300k | ~365 ms | ~1545 | ~24 % |
| 1M | ~970 ms | ~2150 | ~45 % |

**Top non-MoE cut (proposal; engine2's cp_prefill + attn's flat kernel):** one flat-kernel call per (global layer, key
chunk) over ALL 4 source groups' queries (4096 rows with per-row bounds, which the flat kernel already supports), the
key chunks looped inside ONE region per layer (no per-call launch floor).
- j171's T 4096 rates (32k / 64k / 128k local keys: 4.44 / 8.22 / 15.8 ms; ~0.12 ms per 1k keys + 0.6) give, per
  global layer: 300k ~22.8 -> ~10 ms, 1M ~61 -> ~31 ms.
- **Predicted: ~-200 ms per SP step at 300k (-13 %), ~-480 ms at 1M (-22 %); ~-30 ms at 8k.**
- With FP8 global KV on (a C32 lever), the chunk region also dequantizes the gathered pages in torch. Folding the
  dequant into the flat kernel (FP8 pages + per-token scales) would add to this; not measured.
- Second: the local layers' collectives (~2 ms per region): bf16 o-proj all-reduce (~-25 ms per step), engine-side.
- MoE (72 % at 8k) is the moe agent's.

## FP8 global KV write; lower split gate; local prefill core design (j380-j396; 2026-12-05)
**The FP8 decode gap (C32 FP8 split decode +50 ms per step vs BF16, scaffold's j383) is the KV write.** One global
layer's K + V write, 32 gathered rows into 3900-page pools, 1 core (j380 / j386 / j393, byte-checked vs a CPU quantize):

| write | ms | bytes |
|---|---|---|
| bf16 index_copy_ | 0.018 | exact |
| FP8 quantize only | 0.022 | - |
| FP8, uint8 pool, index_copy_ of the rows' uint8 view (main before) | 2.464 | exact |
| FP8, uint8 pool viewed as bf16 | compile error (NCC_IBIR243) | - |
| FP8, uint8 pool, NKI row scatter (kv_pages.page_scatter_kernel) | 0.077 | wrong |
| FP8, int32-word pool [slots, 1, D / 4], index_copy_ | 0.843 | wrong |
| FP8, NKI scatter of int32 words | compile error (NCC_IBIR243) | - |
| **FP8, float8_e4m3fn pool, index_copy_ of the fp8 rows** | **0.024** | **exact** |

- On device, a float8 -> uint8 `.view()` that feeds a kernel input or a further int32 view lowers to a value
  convert, not a bitcast: the wrong rows held each fp8 value as an integer (bytes 103 / 100 / 91 / 92 = 60 / 48 / 22 /
  24 came back as 60 / 48 / 22 / 24), negatives as 0. Inside the uint8 index_copy_ graph it stayed a bitcast.
- Fix (main 600a126 + 904d758, engine2's files, reviewed by engine2): pools held as float8_e4m3fn (cp_attn.KV8_STORE
  "f8", ERGO_KV8_STORE=u8 for the old storage). The readers already took fp8 pools (decode_gather(_dyn), pages_dq).
- **Measured (engine2's j407, C32 B8 x 4 decode_bench, two samples):** FP8 v1cpsg8-c32 step 166.5 / 157.5 ms at 8k,
  168.6 / 173.3 ms at 128k (attn_cp_dec 2.93-3.12 ms per layer) vs BF16 v1cpsg-c32 160.5 / 171.9 ms (2.95 / 3.01);
  j383 before: FP8 214.7 / 218.3 ms (6.0). **FP8 split decode is within ~1 % of BF16.** FP8 truncated cp_check
  (gate 4096: split steps on the new path) 12/12, hidden rel 0.0057; host-KV spill / fill on fp8 pools 36 byte
  checks, 0 bad.

**Lowering kv_split_from (lead).** j383's decode steps (row contexts p50 51k, p90 112k, max 900k): share of steps with
any row past the gate (the split part runs): 256k 1 %, 128k 17 %, 64k 50 %, 32k 55 %. Kernel side per global layer
(j396, FP8, 32 rows, cp_fixed_pages 2048; rep = H 4 over min(ctx, gate) / 4, spl = H 8 over (ctx - gate) / 8):

| gate | rep ms | spl ms | total |
|---|---|---|---|
| 256k (no split at this mix) | 1.76 | - | 1.76 |
| 128k | 1.72 | 0.61 | 2.33 |
| 64k | 1.70 | 0.91 | 2.61 |
| 32k | 1.69 | 1.62 | 3.31 |

- decode_gather_dyn's cost is mostly per row (437k -> 216k rep keys: 1.76 -> 1.69 ms); the split part is a second
  call with its own per-row cost: a 64k gate costs ~+0.85 ms per layer (~+14 ms per split step) in the kernel.
- Collectives: a split step ran 7 per global layer vs 2 (pair q, global q, k, v, two all-to-alls, pair partials);
  QKV1 on split steps (same branch) makes it 4.
- One-call split step (main 5e5bc9d, ERGO_CP_SPL_MERGE=1, default off until a merge-on cp_check): each pair member
  attends H 8 over half of each row's replicated pages plus its split pages in ONE call. **j407, gate 65536 / rep
  2048 at 128k (every row split), FP8, step ms:** no split 168.6 / 173.3; split 208.3 / 217.1 (attn_cp_dec 5.37);
  split with cp_qkv1=0 216.1 / 210.8 (5.47 / 5.34: the split QKV1 is ~neutral); **split + merge 186.9 / 186.7
  (3.59 / 3.68)**: a lower gate then costs ~+15 ms per split step instead of ~+40. Merge-on FP8 truncated cp_check
  (engine2's j418): 12/12, hidden rel 0.0057.

**C32 decode row bucket (lead; j400).** j382's decode steps (BF16 C32 service, step p50 179 ms at ~14 rows): max rows
per group 4 in 27 % of steps, 5 in 57 %, 6 in 11 %; the C32 bucket pads every group to 8 (Bt 32). The global decode
kernel per layer on j382's median 14-row step (dyn, cp_fixed_pages 2048, H 4; padded rows have 0 keys):

| rows per group (Bt) | bf16 ms | FP8 ms |
|---|---|---|
| 8 (32, today) | 1.002 | 1.021 |
| 6 (24) | 0.854 | 0.903 |
| 4 (16) | 0.751 | 0.791 |

- A padded row costs ~0.014 ms per layer (its row loop's setup at 0 trips): 18 of the 32 rows are ~25 % of the
  kernel at this step. Per step (16 global layers): B 6 ~-2.2 ms, B 4 ~-3.8 ms (~1-2 % of the step); the local
  fused block adds ~-0.7 ms at B 4 (j316: 0.118 vs 0.133 ms per layer).
- Cheapest form: only the decode kernel's rows (cp_attn._part_shape's Br: 16 when <= 16 rows have keys, the region
  still Bt) - one more kernel graph per region kind, which warm-up must cover (HBM: j2 ran out of NEFF memory with
  more decode graphs).
- **Batched C32 DSPARK (~14 rows per group) pads attention to the 64-row graph** (DECODE_ROWS 8, 64, ...). dspark's
  j399 (v1cpsg-c32 BF16, 128k, all rows real), ms per layer: global CP B4 2.38 / B8 3.04 (bucket 8), B16 8.10 / B32
  10.69 / B64 15.86 (bucket 64); local B8 1.01, B16 1.96 / B32 1.84 / B64 1.64. Fit (with j400's padded row):
  global = 1.27 + 0.055 per real row + 0.014 per padded row of Bt (within 5-7 %). Attention buckets 16 / 32 per
  group (ERGO_DECODE_ATTN_ROWS=8,16,32,64,256,1024; default off; attention rows are decoupled from the MoE rows as at
  C1): B16 at bucket 16 global 4.8 vs 8.1 ms per layer (-53 ms per step) + local ~1.1-1.3 vs 1.96 (-33 to -43 ms):
  **~-85 to -95 ms per verify step**; B32 at bucket 32 -37 ms (global). CPU: decoupled attention buckets
  (ERGO_DECODE_ATTN_ROWS=1,2,4,8,64) tokens == RefOps on the CP / gated-split / FP8 dp tests. Warm-up: batched
  verify cases at 16 / 32 rows per group (dspark's warm_cases); MoE's >8-row path is moe's.
- **j415 (dspark, buckets 8 / 16 / 32 / 64 on, v1cpsg-c32 BF16, 128k)**: B16 global CP 5.03 ms per layer (predicted
  4.8), local 1.055 (predicted 1.1-1.3): attention -93 ms per step vs j399's 64-row graph; B32 8.56 / 1.26.
- **Shared KV read of a verify block (lead: batched C32 DSPARK; main, default off).** A sequence's S = n + 1 verify
  pieces read the same pages; today each piece is its own decode_gather_dyn row (its own gathers, loop and per-fold
  machinery). decode_gather_dyn S: groups of S rows over one page table, one gather per fold, S x H query columns
  with per-column masks (each piece's own len). cp_attn ERGO_CP_SHARED_S = S (dspark_n + 1): decode_index groups a
  step's runs (a rid's consecutive pieces) into kernel groups, plain rows in their own groups; G = Bt / S when the runs
  fit, else Bt / S + dp (S - 1); not for the stacked ahead-verify variants. ERGO_CP_SHARED_LOOP=merged: one
  fori_loop over all groups (the flattened (row, fold) loop, static form) for the G = Bt / S bucket. Device (j420 /
  j421 / j422, 1 core, ms per global layer):

| verify step (per-rank keys ctx / 4) | today (S 1) | shared, rows loop | shared, merged loop |
|---|---|---|---|
| 16 blocks x 4, 128k, FP8 | 5.36 | 2.27 | **1.80** |
| 16 blocks x 4, 128k, bf16 | 4.95 | 1.80 | |
| 8 blocks x 4, 128k, FP8 | 2.70 | 1.18 | |
| 16 blocks x 4, 32k, FP8 | 3.41 | 1.26 | |
| 8 blocks x 4, 384k, FP8 | 5.50 | 2.21 | 1.77 |
| 3 blocks + 2 plain rows per group (28 groups), FP8 | 5.11 (Bt 64) | **2.64** | 3.13 |

  - Per verify step (16 global layers): -40 ms (3 blocks + 2 plain per group) to -49 / -57 ms (16 full blocks, rows /
    merged) at 128k; the device checks (S 4, rows and merged) 3.3e-3.
  - 12 padded groups cost ~0.4 ms per layer (j422: 2.66 vs 2.27), hence the two buckets; the merged loop runs padded
    groups' (masked) folds every iteration: only for dense groups. Plain C32 decode: merged 1.86 vs rows 1.76 ms at
    j383's mixed 32 rows, 0.99 vs 1.04 at j382's 14 of 32: no change there.
  - CPU / sim: kernel S 4 / 2 (bf16 / FP8, rows / merged) == per-row attention; cp_attn shared index == ungrouped on
    every rank of a gated-split map (rep / spl / mrg parts) and through the kernel in the simulator; dspark's
    batched-verify CPU test (7bde7cf) tokens == plain greedy with ERGO_CP_SHARED_S=4 (rows and merged).
- **One-call split step** (ERGO_CP_SPL_MERGE, branch attn/spl-merge 1abbef9, default off): in a split step rank (g, u)
  attends H 8 over its parity half of each row's replicated pages plus its split pages in one call. CPU: every page
  once over the 2 cp ranks, tokens == RefOps (kvsg8 / kvsg / kvs); device in engine2's j407 (config D).

**Local prefill core for chunks > 1024 rows (design, CPU / sim only).** attn_body's torch core scores every key of
S = kbucket(T + 511) for every row (6.5 ms per layer at T 4096, j360). attn_local.local_prefill_attn runs nkilib's
segmented cte with window 512 (prefill_attn_kernel, j360: 0.617 ms at T 4096) per sequence, its page table / prior /
query padding derived in-region from attn_body's slots_r / kpos / qpos (no host index change). Sim:
test_local_prefill_attn (mid-page chunk at 300k, s < 512, s = 0, T 128-384) within 2e-2 of the torch formula. Not
wired into attn_body (worth ~280 ms per C32 prefill step only if the pieces grow to 4096 rows).

## C1 non-MoE step time: breakdown, floors, cuts (lead, 2026-12-06)
moe's estimate: ~14 ms of a ~38 ms C1 plain step and ~20 ms of a ~55 ms verify step are not MoE. From j280 / j326 /
j358 (C1 decode_bench, block16) and j457 (1 core):

| piece | ms per C1 step | per layer | floor / note |
|---|---|---|---|
| local attention (48 layers, fused nkilib block + norm + all-reduce + a_out) | ~8 | 0.132 in-kernel (j457) | bf16 TensorE floor ~0.14-0.17 (bare GEMV of the 21 MB, j457) |
| global CP attention (16 layers) | ~5.6 (j326 stub delta) | ~0.35 | ends ~0.1, collectives ~0.075, kernel ~0.08, rest glue |
| embed + head + dense | ~0.5-1 | | head GEMV ~67 MB per rank |
| drafter (verify steps) | 3.3 (dspark j454) | | dspark's |

- j457: a bare GEMV of a local layer's attention weights (x @ W_qkv [8192, 768], @ W_out [512, 8192]) costs 0.14-0.17
  ms per layer in either matmul orientation at 8 or 1 rows; the weight DMA alone is ~0.012 ms. TensorE is the bound,
  and today's fused block (0.132 ms including the attention core) sits at it: no bf16 kernel rewrite cuts it.
- Cuts: (1) FP8 attention projection weights (nkilib ROW, opt-in kernel args on main; sim within ~3 %): ~-3 ms per
  step if the fp8 matmul rate is ~2x (j467 measures) - held: the operator has not approved FP8 non-expert weights;
  (2) global-layer glue fusion (head: nkilib qkv with fused RMSNorm + Q / K norm; tail: partial merge + o-proj) ~-1.5
  ms - priced by j467's cp_decode_body cells (full / proj / all, collectives stubbed, + the kernel alone); (3) the
  attention all-reduce over the real rows only (option attn_ar_rows, branch attn/ar-rows ec60a52, reviewed by engine2):
  C1's 8-row attention launches carry one real row per group, so reduce [1, 8192] instead of [8, 8192] fp32 over
  attn_tp, ~-0.8 ms per step; CPU tokens == RefOps with attention 8 rows / MoE 1 row (CP, non-CP, kvsg8); device
  equality + step delta in engine2's j468 (decode_bench C1, A B A B).
  - **Result: no gain, stays default off** (main b89da74). j468: 8k bit-exact, -1.2 ms pipelined; 128k a 0.022
    hidden difference that engine2's j486 (real 4-layer model, C1 shape, 32k / 128k) showed to be a decode_bench
    garbage-KV artifact (bit-identical every step). scaffold's j503 (C1 gate bundle, ERGO_ATTN_AR_ROWS=1): fr A 0 /
    B 1 / C 17, tokens equal, but decode_bench C1 B1 flat to slightly worse (8k 43.97 / 44.07 vs 43.93 / 43.61 ms,
    pipelined 40.65 / 40.84 vs 40.3 / 39.9; 128k +0.3-0.7 ms): the all-reduce payload is not on C1's critical path.
- **FP8 attention weights: no speed** (j467, 1 core, ms per layer): a GEMV of a local layer's 21 MB with fp8 weights
  0.139 vs bf16 0.140; nkilib's fused block with ROW FP8 weights 0.139 vs bf16 0.141 (kernel args on main, no caller).
- **The weight-stream pattern is the lever** (j467 / j495): the same GEMV with moe's stream (partition-major
  weights, 8 KiB runs per partition, HWDGE, ring 8; Sync + Scalar or Sync only alike) 0.066 vs 0.140 ms (ring 4:
  0.071). Re-queuing nkilib's own weight copies on HWDGE (fused_local_kernel_hw) is bitwise equal on device at C1 /
  C32 shapes but 5 % slower (j489). fused_local_kernel_pm (nkilib's block with its two projections on the pm stream;
  main 03cf41d) and local_attn=fused_pm (branch attn/fused-pm a2792ba, CPU-proven) are measured in j508.

## Known-suspect path: cp_prefill_flat (do not enable)
engine2's j456 (FP8 v1cpsg8-c32, SP 4 x 1024 after a 300k prior): the batched flat CP prefill (option cp_prefill_flat,
cp_pre_chunks_body: one region of flat-kernel calls over all groups' queries) gives no wall gain (1607 vs 1610-1636 ms
per SP step; its synced region time is lower, but the per-chunk regions it replaces already overlap) and **a different
token on device** than the default path (251316 vs 109; hidden rel 0.114 at the same position). The CPU proof covered
only the torch path; the batched flat kernel was simulator-checked only. Keep cp_prefill_flat off; it needs a device
equality investigation before any further use.

## Caveats / not yet measured
- `decode_noattn` (projection-only control) failed on an nkilib 2.33 bug (`skip_attention` with `W_out`); the
  projection share is the fitted c0 instead.
- Global decode pools are capped (page ids cycle): the kernel reads the same number of bytes; contents are synthetic.
- Local decode runs with the kernel's block length reduced to 4 tokens (1024-slot window / 256 blocks): DMA-inefficient;
  a 512-slot explicit-mask variant is a known improvement.
- The CP collectives (Q all-gather, partial exchange) are not measured here (engine work; GLM measured ~12.5 us per
  small in-region all-reduce on 4 cores of one chip).

### Decode block (one layer, per rank; QKV + QK-norm + RoPE + attention + KV append + o-proj)

| kind | tq | B | ctx/rank | device ms | no-attn ms | attn ms | KV MB | KV GB/s |
|---|---|---|---|---|---|---|---|---|
| global | 8 | 1 | 16384 | 0.103 |  |  | 8.4 |  |
| global | 8 | 4 | 16384 | 0.183 |  |  | 33.6 |  |
| global | 8 | 16 | 16384 | 0.458 |  |  | 134.2 |  |
| global | 8 | 32 | 16384 | 0.829 |  |  | 268.4 |  |
| global | 8 | 1 | 65536 | 0.181 |  |  | 33.6 |  |
| global | 8 | 4 | 65536 | 0.474 |  |  | 134.2 |  |
| global | 8 | 16 | 65536 | 1.583 |  |  | 536.9 |  |
| global | 8 | 32 | 65536 | 2.933 |  |  | 1073.7 |  |
| global | 8 | 1 | 262144 | 0.475 |  |  | 134.2 |  |
| global | 8 | 4 | 262144 | 1.590 |  |  | 536.9 |  |
| global | 8 | 16 | 262144 | 5.917 |  |  | 2147.5 |  |
| global | 8 | 32 | 262144 | 11.186 |  |  | 4295.0 |  |
| global | 8 | 1 | 1048576 | 1.650 |  |  | 536.9 |  |
| global | 8 | 4 | 1048576 | 6.030 |  |  | 2147.5 |  |
| global | 4 | 1 | 16384 | 0.083 |  |  | 8.4 |  |
| global | 4 | 4 | 16384 | 0.160 |  |  | 33.6 |  |
| global | 4 | 16 | 16384 | 0.417 |  |  | 134.2 |  |
| global | 4 | 32 | 16384 | 0.751 |  |  | 268.4 |  |
| global | 4 | 1 | 65536 | 0.156 |  |  | 33.6 |  |
| global | 4 | 4 | 65536 | 0.443 |  |  | 134.2 |  |
| global | 4 | 16 | 65536 | 1.452 |  |  | 536.9 |  |
| global | 4 | 32 | 65536 | 2.829 |  |  | 1073.7 |  |
| global | 4 | 1 | 262144 | 0.454 |  |  | 134.2 |  |
| global | 4 | 4 | 262144 | 1.569 |  |  | 536.9 |  |
| global | 4 | 16 | 262144 | 5.475 |  |  | 2147.5 |  |
| global | 4 | 32 | 262144 | 10.787 |  |  | 4295.0 |  |
| global | 4 | 1 | 1048576 | 1.644 |  |  | 536.9 |  |
| global | 4 | 4 | 1048576 | 6.064 |  |  | 2147.5 |  |
| global | 1 | 1 | 16384 | 0.070 |  |  | 8.4 |  |
| global | 1 | 4 | 16384 | 0.144 |  |  | 33.6 |  |
| global | 1 | 16 | 16384 | 0.397 |  |  | 134.2 |  |
| global | 1 | 32 | 16384 | 0.731 |  |  | 268.4 |  |
| global | 1 | 1 | 65536 | 0.143 |  |  | 33.6 |  |
| global | 1 | 4 | 65536 | 0.436 |  |  | 134.2 |  |
| global | 1 | 16 | 65536 | 1.382 |  |  | 536.9 |  |
| global | 1 | 32 | 65536 | 2.720 |  |  | 1073.7 |  |
| global | 1 | 1 | 262144 | 0.428 |  |  | 134.2 |  |
| global | 1 | 4 | 262144 | 1.590 |  |  | 536.9 |  |
| global | 1 | 16 | 262144 | 5.254 |  |  | 2147.5 |  |
| global | 1 | 32 | 262144 | 10.482 |  |  | 4295.0 |  |
| global | 1 | 1 | 1048576 | 1.584 |  |  | 536.9 |  |
| global | 1 | 4 | 1048576 | 6.138 |  |  | 2147.5 |  |
| local | 8 | 1 | win 512 (1024 slots) | 0.092 |  |  | 0.5 |  |
| local | 8 | 4 | win 512 (1024 slots) | 0.111 |  |  | 2.1 |  |
| local | 8 | 8 | win 512 (1024 slots) | 0.127 |  |  | 4.2 |  |
| local | 8 | 16 | win 512 (1024 slots) | 0.131 |  |  | 8.4 |  |
| local | 8 | 32 | win 512 (1024 slots) | 0.166 |  |  | 16.8 |  |
| local | 8 | 64 | win 512 (1024 slots) | 0.230 |  |  | 33.6 |  |
| local | 4 | 1 | win 512 (1024 slots) | 0.068 |  |  | 0.5 |  |
| local | 4 | 4 | win 512 (1024 slots) | 0.088 |  |  | 2.1 |  |
| local | 4 | 8 | win 512 (1024 slots) | 0.101 |  |  | 4.2 |  |
| local | 4 | 16 | win 512 (1024 slots) | 0.132 |  |  | 8.4 |  |
| local | 4 | 32 | win 512 (1024 slots) | 0.140 |  |  | 16.8 |  |
| local | 4 | 64 | win 512 (1024 slots) | 0.196 |  |  | 33.6 |  |
| local | 2 | 1 | win 512 (1024 slots) | 0.060 |  |  | 0.5 |  |
| local | 2 | 4 | win 512 (1024 slots) | 0.077 |  |  | 2.1 |  |
| local | 2 | 8 | win 512 (1024 slots) | 0.089 |  |  | 4.2 |  |
| local | 2 | 16 | win 512 (1024 slots) | 0.122 |  |  | 8.4 |  |
| local | 2 | 32 | win 512 (1024 slots) | 0.183 |  |  | 16.8 |  |
| local | 2 | 64 | win 512 (1024 slots) | 0.175 |  |  | 33.6 |  |
| local | 1 | 1 | win 512 (1024 slots) | 0.054 |  |  | 0.5 |  |
| local | 1 | 4 | win 512 (1024 slots) | 0.072 |  |  | 2.1 |  |
| local | 1 | 8 | win 512 (1024 slots) | 0.085 |  |  | 4.2 |  |
| local | 1 | 16 | win 512 (1024 slots) | 0.113 |  |  | 8.4 |  |
| local | 1 | 32 | win 512 (1024 slots) | 0.177 |  |  | 16.8 |  |
| local | 1 | 64 | win 512 (1024 slots) | 0.240 |  |  | 33.6 |  |

### Prefill attention (one layer, one sequence chunk, per rank; nkilib attention_segmented_cte)

| kind | tq | T | prior | device ms | TF/s |
|---|---|---|---|---|---|
| global | 8 | 2048 | 0 | 0.343 | 25.0 |
| global | 8 | 2048 | 32768 | 5.198 | 54.5 |
| global | 8 | 2048 | 131072 | 19.692 | 56.3 |
| global | 8 | 2048 | 524288 | 77.628 | 56.8 |
| global | 8 | 4096 | 0 | 0.777 | 44.2 |
| global | 8 | 4096 | 32768 | 9.606 | 60.8 |
| global | 8 | 4096 | 131072 | 35.887 | 62.2 |
| global | 8 | 4096 | 524288 | 141.202 | 62.5 |
| global | 8 | 8192 | 0 | 2.179 | 63.1 |
| global | 8 | 8192 | 32768 | 18.961 | 65.2 |
| global | 8 | 8192 | 131072 | 68.929 | 65.8 |
| global | 8 | 8192 | 524288 | 268.304 | 66.1 |
| global | 4 | 2048 | 0 | 0.241 | 17.8 |
| global | 4 | 2048 | 32768 | 2.837 | 50.0 |
| global | 4 | 2048 | 131072 | 10.600 | 52.3 |
| global | 4 | 2048 | 524288 | 41.668 | 52.9 |
| global | 4 | 4096 | 0 | 0.462 | 37.2 |
| global | 4 | 4096 | 32768 | 5.051 | 57.8 |
| global | 4 | 4096 | 131072 | 18.703 | 59.7 |
| global | 4 | 4096 | 524288 | 73.341 | 60.2 |
| global | 4 | 8192 | 0 | 1.183 | 58.1 |
| global | 4 | 8192 | 32768 | 9.831 | 62.9 |
| global | 4 | 8192 | 131072 | 35.503 | 63.9 |
| global | 4 | 8192 | 524288 | 138.190 | 64.1 |
| global | 1 | 2048 | 0 | 0.186 | 5.8 |
| global | 1 | 2048 | 32768 | 1.053 | 33.6 |
| global | 1 | 2048 | 131072 | 3.647 | 38.0 |
| global | 1 | 2048 | 524288 | 13.958 | 39.5 |
| global | 1 | 4096 | 0 | 0.258 | 16.7 |
| global | 1 | 4096 | 32768 | 1.655 | 44.1 |
| global | 1 | 4096 | 131072 | 5.837 | 47.8 |
| global | 1 | 4096 | 524288 | 22.546 | 49.0 |
| global | 1 | 8192 | 0 | 0.583 | 29.5 |
| global | 1 | 8192 | 32768 | 2.943 | 52.5 |
| global | 1 | 8192 | 131072 | 10.014 | 56.6 |
| global | 1 | 8192 | 524288 | 38.288 | 57.9 |
| local | 8 | 2048 | 100000 | 0.655 | 9.8 |
| local | 8 | 4096 | 100000 | 1.216 | 10.6 |
| local | 8 | 8192 | 100000 | 2.337 | 11.0 |
| local | 4 | 2048 | 100000 | 0.335 | 9.6 |
| local | 4 | 4096 | 100000 | 0.617 | 10.4 |
| local | 4 | 8192 | 100000 | 1.188 | 10.8 |
| local | 1 | 2048 | 100000 | 0.117 | 6.9 |
| local | 1 | 4096 | 100000 | 0.175 | 9.2 |
| local | 1 | 8192 | 100000 | 0.315 | 10.2 |

### Prefill pieces (per rank, one layer)

| op | tq | T | device ms |
|---|---|---|---|
| kv_write |  | 2048 | 0.055 |
| kv_write |  | 4096 | 0.098 |
| kv_write |  | 8192 | 0.182 |
| o_proj | 8 | 2048 | 0.260 |
| o_proj | 8 | 4096 | 0.499 |
| o_proj | 8 | 8192 | 0.995 |
| o_proj | 4 | 2048 | 0.144 |
| o_proj | 4 | 4096 | 0.261 |
| o_proj | 4 | 8192 | 0.498 |
| o_proj | 2 | 2048 | 0.094 |
| o_proj | 2 | 4096 | 0.148 |
| o_proj | 2 | 8192 | 0.274 |
| o_proj | 1 | 2048 | 0.083 |
| o_proj | 1 | 4096 | 0.127 |
| o_proj | 1 | 8192 | 0.228 |
| prefill_qkv | 8 | 2048 | 0.484 |
| prefill_qkv | 8 | 4096 | 0.968 |
| prefill_qkv | 8 | 8192 | 1.968 |
| prefill_qkv | 4 | 2048 | 0.323 |
| prefill_qkv | 4 | 4096 | 0.619 |
| prefill_qkv | 4 | 8192 | 1.270 |
| prefill_qkv | 2 | 2048 | 0.218 |
| prefill_qkv | 2 | 4096 | 0.405 |
| prefill_qkv | 2 | 8192 | 0.805 |
| prefill_qkv | 1 | 2048 | 0.182 |
| prefill_qkv | 1 | 4096 | 0.326 |
| prefill_qkv | 1 | 8192 | 0.645 |

