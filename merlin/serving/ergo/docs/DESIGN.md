# Ergo on Trn2 — design (skeleton)

Status: skeleton. The layout decision is filled in by the simulator workstream; the other sections by their owners.

## Model facts that shape the design
- 64 decoder layers, hidden 8192, 64 Q heads / 8 KV heads, head_dim 128 (GQA 8:1), RoPE theta 1e6.
- Attention: sliding window 512 on local layers, a global layer every 4 (exact global indices: from the reference
  modeling code, recorded in docs/INTERFACES.md "Reference API").
- Layer 0 dense MLP (intermediate 32768); layers 1..63 MoE: 256 routed experts top-8 (sigmoid top-k, scaling
  sqrt(8)), expert output RMSNorm, 1 shared expert (intermediate 8192), expert intermediate 4096.
- vocab 262,144 (untied embeddings), eos [1, 248], always reasons (`<ctrl1>...<ctrl2>`), tool calls `<ctrl3>{json}<ctrl4>`.
- Weights: experts FP8 E4M3 + block scales (~550 GB?), the rest BF16. KV BF16.

## KV cache
- Per token per layer: 2 x 8 x 128 x 2 B = 4 KiB (unsharded); global layers (16) carry the long context, sliding
  layers (48) at most 512 tokens per sequence.
- Sliding layers: per-sequence ring buffer of 512 (+ chunk) slots; never paged or prefix-cached beyond the window.
  On a prefix-cache hit, the window state at the hit boundary must be recomputed or stored with the cached prefix
  (decision: see "Prefix cache" below).
- Global layers: paged (block size TBD), prefix-cacheable, offloadable to the host KV tier.

## v10.8 (2026-12-06): j459 (FP8 C32, valid) against the v10.7 stack

**What j459 was** (scaffold): v1cpsg8-c32 FP8 with 3900 pages per rank, default split gate 262,144, host tier 24,576 pages
per group.
- **Policy knobs:** sp_oldest, admit_skip_s 600, admit_hit_first, admit_dedup, decode_target_ms 600, sp_resume_min 6144.
- **Code:** main 3e1acea, before the scheduler fix fe31c67.
- **Result:** valid, 0 errors, 93 requests, **361.4 tok/s/chip**.

**What the scored window shows** (from the step trace, last 928 s):
- **Prefill:** 1,895 tok/s busy, 418 s. SP resumes lift it from j382's 1,761.
- **Decode:** 200 ms per step at 18 rows, 366 s.
- **Host gap:** **~94 ms per step, 148 s (16 %)**. This is scheduler time: the larger FP8 pool and host tier grew the
  eviction-order and lookup scans back to the size af970b5 had removed. fe31c67 fixes it (replay: schedule() 43 ->
  12.6 ms).
- **Cache:** read 87.1 % against a theoretical 88.4 %.

| | tok/s/chip | inputs |
|---|---|---|
| v10.7 stack, "+ FP8 3900 + host 24-32k + lower kv_split_from" row | 393 | k 1.5, P 1,761, gap 82 ms |
| **j459 measured** | **361.4 (-8 %)** | |
| closed loop with j459's measured inputs (P 1,895, gap 94 / 92 ms, j415 step curve x 1.02), k 1.5 / 1.69 | 398 / 344 | brackets the measurement |
| same inputs with the gap at ~3 ms (what fe31c67 should restore) | 499 / 472 | prediction: **+30-38 %** |

The model reproduces j459 when given its measured component costs. The -8 % miss splits into three parts:
- the larger gap (94 against the 82 ms assumed): about -10 %;
- the faster prefill from SP resumes: +5 %;
- reuse slightly below the stack's k = 1.5: k 1.69 fits the j382-calibrated ratio of read to theoretical.

The split gate was not lowered in j459, so the "lower kv_split_from" part of that row is still unmeasured.

**Next measurement** (fe31c67 + ERGO_KV_BATCH_OPS=1 on 6b7cfd5): **~470-500 tok/s/chip** if the gap returns to a few
milliseconds.

**j490 (2026-12-06, scaffold): the fe31c67 rerun lands inside the prediction.** Committed FP8 C32 profile on main
25c7e6f, with the fe31c67 scheduler fix and engine2's past-gate warm-up, KV batch ops off.
- **Result:** valid, 0 errors, 123 requests, **489.9 tok/s/chip**, against the ~470-500 predicted above.
- **Host gap:** 6.7 ms per decode step and 7.4 ms per prefill step, 32 s in total (j459: 148 s).
- **Prefill:** 1,656 tok/s busy (lower than j459's 1,895).
- **Decode:** 186 ms per step at 20 rows.
- **Cache read:** 91.4 %, against a theoretical 91.7 %.
- **Latency:** TTFT p50 18.3 s, ITL p50 374 ms.

| | tok/s/chip |
|---|---|
| v10.8 prediction (j459 inputs, gap ~3 ms) | 470-500 |
| **j490 measured** | **489.9** |
| closed loop with j490's measured inputs (P 1,656, gap 6.7 / 7.4 ms), k 1.4 / 1.57 | 493 / 429 |

Reuse is now at the theoretical optimum for this mix. The model fits best at k ≈ 1.4: the j382-calibrated mapping (1.57)
reads ~12 % low. As in j382, the model over-weights prefill at saturation (f_p 0.66 against 0.49 measured).

**What is left on the block=1 path** (v10.6-v10.7 stack, now from ~490):
- SP prefill for prefix-hit follow-ups: still 1,656 tok/s busy;
- the lower kv_split_from;
- padded-row skip and migration;
- prefill at 12-20k tok/s;
- batched DSPARK, all sequences verifying: ~2.1-2.3k with one-pass and shared KV.

## v10.7 (2026-12-05): DSPARK re-priced on j415's served-path step curve; one-pass MoE and shared KV read added

**Inputs.** Results in `~/ergo-sim-runs/agentx/v105/stack_v4.txt`; code `stack3.py`, run with `STEP_JSON` pointing at j415's
decode_bench.json.
- **j399's 117 -> 368 ms MoE jump was a bench-config artifact** (moe's j414): without moe_prefill, R > 16 ran the torch
  dense body.
- **j415 (dspark) re-measures the step as served at C32** (moe_prefill = nki2, row buckets 8 / 16 / 32 / 64, block 1,
  v1cpsg-c32, 128k context):

  | rows/group | step | MoE | CP attention | local attention |
  |---|---|---|---|---|
  | 4 | 157.3 ms | 104.4 ms (decode kernel) | 37.9 ms | 48.2 ms |
  | 8 | 169.3 ms | 113.5 ms (decode kernel) | 50.0 ms | 54.7 ms |
  | 16 | 241.5 ms | 151.7 ms (chunked decode kernel) | 81.8 ms | 53.2 ms |
  | 32 | 323.2 ms | 162.4 ms (nki2) | 138.8 ms | 64.0 ms |

- **The model's step curve:** it interpolates j415, shifts it to j382's live 181 ms at 3.4 rows/group, then applies the
  padded-row skip (-7.5 %), FP8 +2 % and a 5 ms drafter.
- **Two landing variants (estimates):**
  - moe's one-pass decode (j417, `ERGO_MOE_DECODE_1PASS=1`): step about 208 / 299 ms at 16 / 32 rows/group;
  - attn's shared KV read (`ERGO_CP_SHARED_S=4`): -34 ms at 16 rows/group, modelled as 0.77 x the CP-attention re-read
    cost.
- **Everything before the DSPARK step is unchanged from v10.6.** The plain rows sit on the burst cliff: 1.26-1.52k at
  12k prefill, depending on which side the fixed point lands.

DSPARK rows (S = 4, acceptance 3.0), all on top of v10.6's stack through prefill at 12k:

| row | j382 mix | fast mix | **closed loop** | kind |
|---|---|---|---|---|
| plain block 1 (v10.6 stack through 12k prefill) | 775 | 925 | 1,256-1,520 (cliff) | prediction |
| (2a) verify only in the rows free under 8 per group | 1,199 | 1,316 | 1,520 (tokens per step x1.06: decode slots are full) | prediction |
| **(2) every decoding sequence verifies, on today's served path** (314 ms step at ~28 rows/group) | 1,423 | 1,695 | **2,078** | prediction (step measured) |
| (2) with acceptance 2.9 / 3.1 | 1,389 / 1,457 | 1,648 / 1,741 | 2,060 / 2,114 | range |
| **+ moe one-pass decode** (287 ms) | 1,523 | 1,879 | **2,153** | prediction (estimate) |
| **+ one-pass + attn shared KV read** (230 ms) | 1,662 | 2,122 | **2,379** | prediction (estimate) |
| one-pass + shared, reuse at the trace optimum (k = 1) | 1,672 | 2,246 | 2,460 | bound |
| one-pass + shared, prefill 20k | 1,920 | 2,328 | 2,534 | bound |
| one-pass + shared, without the capacity levers (k = 1.9) | 1,542 | 1,524 | 2,187 | sensitivity |
| [blocked] DSPARK on block 16, k = 1, prefill 20k | 3,425 | 4,698 | 4,625 | bound (multi-row bug) |

**Reading it:**
- **The jump-present policy (2a) is now irrelevant.** On the served path, having every sequence verify is the policy: +37
  % over plain on the cliff's high side (1,520 -> 2,078) and +65 % over its low side.
  - On the fixed mixes the gain is +84 % (j382 mix) and +83 % (fast mix).
  - Per-user ITL is ~145 ms, safely under the ~210 ms cliff.
- **One-pass MoE adds +4 %. The shared KV read adds +10 % more** (the step falls from 314 to 230 ms).
- **With DSPARK, prefill keeps binding to ≥ 20k tok/s:**

  | P (tok/s) | 2.6k | 4k | 6k | 9k | 12k | 20k | 50k |
  |---|---|---|---|---|---|---|---|
  | (2) as served | 1,048 | 1,245 | 1,655 | 1,980 | 2,078 | 2,197 | 2,322 |
  | (2) + one-pass + shared | 1,215 | 1,645 | 1,990 | 2,190 | 2,379 | 2,534 | 2,796 |

**Drafter update (dspark j454, 2026-12-06): measured, not 5 ms.** The batched drafter costs 5.5 ms + 0.25 ms per slot
of device time (13.5 ms at 32 slots, 7.5 ms at 8), plus 2.1 ms of host plan, run serially with the target. That is ~15.6 ms
per verify step at C32. Re-run (`stack_v5.txt`), closed loop:

| row | 5 ms drafter | j454 drafter |
|---|---|---|
| (2) as served | 2,078 | **2,060** |
| acceptance 2.9 / 3.1 | 2,060 / 2,114 | 2,007 / 2,078 |
| + one-pass | 2,153 | **2,120** |
| + one-pass + shared KV | 2,379 | **2,268** |
| + one-pass + shared, k = 1 | 2,460 | 2,434 |
| + one-pass + shared, prefill 20k | 2,534 | 2,502 |

j438 (4 layers) was token-exact with and without the shared KV read.

**Revised headline on the block=1 path (with the j454 drafter):** ~2.1k tok/s/chip with DSPARK as served, ~2.3k with
one-pass + shared KV, ~2.5k with prefill at 20k. Block 16 stays the big blocked step (DSPARK on block 16: ~4.6k bound).

## v10.6 (2026-12-05): stack re-run with j399 block=1 step costs, j397 host gap, ERGO_STEP_DELTA off

**What changed since v10.5.** Results are in `~/ergo-sim-runs/agentx/v105/stack_v3.txt` and `supp_v2.txt`; code is `closedloop2.py` and `stack2.py`.
- **Block=1 decode step: now measured (j399, dspark).** At 128k context:

  | rows per group | 4 | 8 | 16 | 32 | 64 |
  |---|---|---|---|---|---|
  | step | 158.9 ms | 171.7 ms | 538.7 ms | 588.5 ms | 690.6 ms |

  - Past 8 rows per group the step switches path, not slope. The MoE leaves the NKI decode kernel for ffn_moe_kl (flat at about 370 ms), and CP attention runs the padded 64-row graphs.
  - The model offsets j399 by +24 ms so it matches j382's live 181 ms at 3.4 rows per group.
- **Host gap: measured (scaffold j397).** After af970b5 it is about 3 ms per decode step (gap 0.3 ms, bcast 1.2 ms, peer receive 1.5-2 ms) and about 3 ms per prefill step. The "rest of the gap" bound is gone.
- **ERGO_STEP_DELTA: out of the stack.** It failed the fr gate (44 of 550 tier-A flips on prefix-hit prefills), so it is off.
- **Model fixes.**
  - Decode rows now come from each request's decode interval inside the window.
  - The fixed point runs 28 iterations. Some v10.5 rows had not converged: plain at 12k read 1,051 there.
- **Labels and noise.** Numbers are predictions unless marked. The closed loop jitters about ±3 %. A real cliff sits between about 1.25k and 1.6k (below).

| step (cumulative) | j382 mix | fast mix | **closed loop** | kind |
|---|---|---|---|---|
| today: j382 config | 288 | 278 | **271** (calibration; 257 measured) | |
| + FP8 3900 with the write fix, host 24-32k pages, kv_split_from below 262144 | 308 | 413 | 393 | prediction |
| + SP prefill for prefix-hit follow-ups (1,761 -> 2,620 tok/s) | 370 | 475 | 525 | prediction |
| **+ host gap from af970b5** (82 -> ~3 ms per step, measured on j397) | 463 | 611 | **707** | prediction; gap measured |
| + (3) async host KV tier, 24-48k pages | 475 | 652 | 743 | prediction |
| + (4) padded-row skip + follow-up migration (block 1, -7.5 %) | 496 | 687 | 792 | prediction |
| **+ (1) prefill at 12k tok/s** | 775 | 924 | **1,256** | prediction |
| (1) prefill at 20k tok/s | 827 | 962 | 1,598 | bound |
| + (2a) DSPARK S = 4 with the 64-row jump still there: verify only in rows free under 8 per group | 1,195 | 1,312 | ~1.25-1.5k (about plain) | prediction |
| **+ (2b) DSPARK S = 4 with the jump fixed** (moe): every decoding sequence verifies; step 277 ms at 27.5 sequences | 1,504 | 1,862 | **2,203** | prediction, needs the fix |
| (2b) with acceptance 2.9 / 3.1 | 1,469 / 1,539 | 1,812 / 1,912 | 2,153 / 2,197 | range |
| (2b) + shared KV read across a sequence's S rows (attn kernel) | 1,578 | 1,996 | 2,268 | bound |
| (2b) + reuse at the trace optimum (k = 1) | 1,513 | 1,957 | 2,251 | bound |
| (2b) without the capacity levers (k = 1.9) | 1,406 | 1,385 | 2,038 | sensitivity |
| [blocked] plain block 16 + pipelining + skip-pad, through 12k prefill | 1,884 | 2,468 | 2,585 | bound, blocked by the multi-row bug |
| [blocked] DSPARK S = 4 on block 16, k = 1, prefill 20k | 3,425 | 4,698 | 4,625 | bound, blocked |

**Reading it:**
- **The host gap is now the biggest single block=1 step** (+35 % in the closed loop), and it is measured.
- **Prefill to 12-20k is next:** +60-100 %.
- **(2a) DSPARK while the jump is unfixed pays only when decode is sparse.**
  - On the j382 mix (3.4 sequences per group) it is +54 %, matching dspark's +45-55 %.
  - Once prefill is fast, decode fills 7.4 of 8 slots per group. Tokens per step then rise only 6 %, and the closed loop is
    about the same as plain.
- **(2b) needs the MoE path fix:** +40-75 % over plain, depending on which side of the cliff plain lands.
- **The capacity levers** are worth +8 % in the closed loop at the end and +34 % at the fast mix (where BF16 reuse collapses).

**The cliff.** Plain prefill at 9-12k gives 1,256, and at 20k gives 1,598. Most of the step is the 300 s burst: 19 requests,
about 4-5 M prompt tokens, with outputs up to ~4,800 tokens. It counts only if its outputs finish before 922 s. In this
model that happens at an ITL of about 210 ms or less (and fails at about 225 ms). Below the cliff the window loses about
a quarter of its tokens. So per-user ITL near 0.2 s matters to the score, not only device capacity.

**Prefill rate where it stops binding** (end of stack, closed loop):

| P (tok/s) | plain | (2a) | (2b) |
|---|---|---|---|
| 2.6k | 792 | 811 | 1,168 |
| 4k | 997 | 1,053 | 1,557 |
| 6k | 1,147 | 1,251 | 1,774 |
| 9k | 1,256 | 1,555 | 2,065 |
| 12k | 1,256 | 1,520 | 2,203 |
| 20k | 1,598 | 1,603 | 2,322 |
| 50k | 1,664 | 1,681 | 2,515 |

- **Plain stops being prefill-bound at about 12-20k** (f_p 0.12 at 20k; +4 % more out to 50k).
- **(2b) stops at about 20k** (+8 % more out to 50k).

**Operator check, converged re-run (same conclusion as v10.5).** These use HBM-roofline step costs, a 3 ms host gap and k 1.33.

| prefill (tok/s) | 12k | 20k | 40k |
|---|---|---|---|
| plain (23 ms step) | 3.9k | 5.0k | 5.7k |
| DSPARK S = 4 (35-44 ms verify, acceptance 3.0) | 5.1-5.3k | 6.6-7.1k | 7.8-8.8k |

So my ceiling is about 5-6k plain and about 7-9k with DSPARK, against the note's 6.5-8k and 10-14k.

## v10.5 (2026-12-05): closed-loop harness model; four gaps priced and stacked; the operator's 6.5-8k / 10-14k checked

**New tool (CPU only).** `~/ergo-sim-runs/agentx/v105/{demand,closedloop,stack,supp}.py`, results `stack_v1.txt`, `supp_v1.txt`.
- **Harness side.** It replays the scored phase as harness 1.0.13 applies it:
  - the 34 trees start where GLM j40's scored phase started (same seed, so the same schedule for every server);
  - corpus end-to-start delays, capped at 300 s;
  - sync subagent joins;
  - lanes recycle into dataset rows 32.. (48 entries).
- **Validated on GLM j40:** with a GLM-like unloaded latency, 426 requests and 38.03 M tokens, **2,578 tok/s/chip**, against
  j40's 451 requests and 37.95 M tokens (2,573 on completed tokens).
- **Server side** (all estimates):
  - prefill at P tok/s on uncached tokens × k, where k is the reuse loss against the trace's own prefix reuse;
  - a host gap per step;
  - decode steps of τ(rows) yielding a tokens per row;
  - a fixed point on prefill share f_p, decode rows, TTFT and ITL = (τ + gap) / a / (1 - f_p).
- **Calibration:** k = 1.9 reproduces j382 (259 vs 257).
- **Known limitation:** the model has no admission queue. At today's point it gives f_p 0.72 against j382's measured 0.49, so
  it over-weights prefill near saturation. Early prefill levers may read high; the error shrinks as f_p falls.

**Harness demand** (unloaded latency, no server limit; 0.25x / 0.1x = GLM j40's latency scaled down):

| unloaded latency | tok/s/chip |
|---|---|
| zero | **20,380** (2,319 requests, mean OSL 943) |
| 0.1x GLM j40 (TTFT ~1.3 s, TPOT 7 ms) | 12,670 |
| 0.25x (TPOT 17.5 ms) | 7,670 |
| 0.5x | 4,870 |
| 1x (≈ j40) | 2,578 |
| 2x | 1,730 |
| 3x | 1,010 |

So the harness binds only above ~5-10k. Below that, throughput is set by Ergo's device time per request and per-user latency.

**The stack** (block = 1 throughout: engine2's j389 did not fix the multi-row bug):
- **Closed loop** = the harness model above; it is the number to quote.
- **j382 mix / fast mix** = device capacity on fixed request mixes (v10.4 method). They are before the ~11 % cutoff waste
  j382 showed (288 there against 257 measured).

| step (cumulative) | j382 mix | fast mix | **closed loop** | kind | model state |
|---|---|---|---|---|---|
| today: j382 config | 288 | 278 | **259** (calibrated) | measured 257 | f_p 0.72, ITL 1.0 s |
| + FP8 3900 with the write fix + host 24-32k + kv_split_from below 262144 | 308 | 413 | 393 | prediction | |
| + SP prefill for prefix-hit follow-ups (P 1,761 -> 2,620) | 370 | 475 | 507 | prediction | |
| + host gap: af970b5 + ERGO_STEP_DELTA (82 -> 57 ms) | 396 | 512 | 577 | prediction | |
| **+ (3) async host KV tier** (write-through during prefill, batched H2D prefetch, 24-48k pages; k 1.5 -> 1.33 = GLM j40's achieved reuse) | 405 | 542 | **608** | prediction | |
| **+ (4) padded-row skip + follow-up migration** on block 1 (τ 197 -> 182 ms at 32 rows) | 415 | 560 | **660** | prediction | |
| **+ (1) prefill 12k tok/s** | 601 | 713 | **1,051** | prediction | f_p 0.14, ITL 279 ms |
| (1) at 20k tok/s | 632 | 735 | 1,097 | bound | |
| **+ (2) batched DSPARK S = 4 on block 1** (B ≤ 32; acceptance 3.0; each verify row reads its KV; drafter 5 ms; step 282 ms at 32 sequences / 128 rows) | 1,226 | 1,518 | **1,993** | prediction (step: estimate pending j399) | ITL 156 ms |
| acceptance 2.9 / 3.1 | 1,195 / 1,255 | 1,476 / 1,560 | 1,986 / 2,054 | range | |
| shared KV read across a sequence's S rows (attn kernel change) | 1,276 | 1,602 | 2,100 | bound | |
| rest of the host gap found (3 ms) | 1,445 | 1,808 | 2,190 | bound | |
| reuse at the trace optimum (k = 1) | 1,231 | 1,585 | 2,090 | bound | |
| capacity levers absent at this speed (k back to 1.8, about today's; at the fast mix BF16 reuse collapses) | 1,156 | 1,171 | 1,904 | sensitivity | |
| [blocked] plain block 16 + pipelining + skip-pad (~60 ms at 32 rows), stack through 12k prefill | 1,139 | 1,411 | 1,985 | bound (blocked by the multi-row bug) | |
| [blocked] DSPARK S = 4 on block 16, gap 3 ms, k = 1, prefill 20k | 3,433 | 4,710 | 4,239 | bound (blocked) | |

**Per gap:**
- **(1) Prefill 12-20k tok/s** (MoE a2a dispatch, FP8-activation prefill, multi-layer block_prefill, fused CP global prefill):
  **660 -> 1,051 (12k) / 1,097 (20k)** on the plain block=1 stack.
  - **Where prefill stops binding:**

    | P (tok/s) | 2.6k | 4k | 6k | 9k | 12k | 20k | 50k |
    |---|---|---|---|---|---|---|---|
    | plain | 660 | 823 | 973 | 1,020 | 1,051 | 1,097 | 1,190 |
    | DSPARK | 1,028 | 1,176 | 1,655 | 1,909 | 1,993 | 2,146 | 2,222 |

  - **Plain block 1 stops being prefill-bound at ~9k tok/s** (f_p 0.18). With DSPARK it is ~12-20k (f_p 0.27 -> 0.18).
  - At roofline decode steps (below), prefill binds up to ≥ 40k.
- **(2) Batched DSPARK S = 4 on block 1:** **+90 % (1,051 -> 1,993)**.
  - The step is mostly region overhead: 166 ms base, plus 0.295 ms per verify row (MoE rows and collectives), plus
    attention read per row, plus 5 ms drafter, plus an estimated +20 ms jump to the 64-row graphs past 8 rows per group.
  - Verify-rows-per-group slope, the jump and the drafter are estimates until j399 (dspark).
  - S = 7-8 is blocked by the same multi-row bug.
- **(3) Async host KV tier: +5 % here (577 -> 608)**, and the precondition for the fast mix.
  - **Sustained reuse:** an active set of ~7 M tokens fits in HBM FP8 ~3.8 M plus host 24k (~6.3 M effective; j382's
    12,288 behaved like ~half nominal) to 48k (~12.6 M) pages. Expected sustained read: ~88-91 % at 24k (LRU misses on
    the 300 s idle burst) and ~92-94 % at 32-48k. GLM j40 reached 92.1 % against a theoretical 94.9 %.
  - **Synchronous reload cost:** not isolated in j382's trace. Async removes it, plus the spill-at-eviction stall.
  - **Where it matters:** the uniform-k closed loop under-states this lever at the fast mix. If BF16 reuse collapses on big
    contexts (v10.4: 18.2k uncached per request), the fast-mix column drops 1,518 -> 1,171 without it.
- **(4) Decode follow-through on block 1: +8.5 % (608 -> 660)**.
  - Padded-row skip at 14 of 32 active rows plus migration: τ -7.5 %.
  - Block 16 + pipelining: bound only, blocked. Plain block 16 would roughly double plain (1,051 -> 1,985). DSPARK on
    block 16 is ~4.2k.

**Operator note check (6.5-8k plain, 10-14k batched DSPARK).** I agree on the order of magnitude and on the DSPARK
ratio, and disagree on the levels.
- **What the figures correspond to:** the harness demand at an unloaded per-user TPOT of ~17.5 ms (7.7k) and ~7 ms (12.7k).
- **Why the closed loop comes out lower:** prefill and decode share one device, so ITL is inflated by 1 / (1 - f_p). The
  same model with HBM-roofline steps gives:
  - **plain:** 23 ms (162 of 256 experts touched per layer at 32 rows, ~14 ms of FP8 expert reads; non-expert 4 ms; KV
    ~5 ms) plus a 3 ms gap: **3.9k / 5.0k / 5.7k** at prefill 12k / 20k / 40k;
  - **DSPARK S = 4, acceptance 3.0:** 35-44 ms verify: **5.0-5.3k / 6.6-7.1k / 7.8-8.7k**.
- **So the plain ceiling is ~5-6k and the DSPARK ceiling ~7-9k,** with prefill ≥ 20-40k tok/s and roofline steps (no
  collective or launch overhead). 10-14k needs verify steps ≤ ~25 ms, acceptance above 3 (S = 6-8, blocked) or prefill
  well beyond 40k.
- **DSPARK over plain:** my ratio is 1.4-1.5x; the note's is 1.5-1.75x.
- **On today's block=1 path** the ceilings are ~1.1k plain and ~2.0-2.2k DSPARK. Block 16 roughly doubles both (both rows
  blocked).

## v10.4 (2026-12-05): think time re-derived from the harness; v10.3's ~440 cap withdrawn; C32 levers re-ranked against device capacity

Operator correction, accepted: v10.3's ~203 s "tool / think time" and its ~440 tok/s/chip ceiling are wrong. Inputs:
j382's export and step trace; GLM j40's export (`glm5-trn2/.vibesys-state/.artifacts/glm-agentx-uc-c32/j40`, read
only); harness 1.0.13 source (`aiperf/timing/strategies/agentic_replay.py`); the corpus `traces_uncapped.jsonl`.
Scripts: `~/ergo-sim-runs/agentx/v104/{gaps,corpgap,mix}.py`. No device jobs.

**(1) Think time, as the harness applies it.** After a turn returns, the next turn waits its recorded end-to-start gap,
`t[k+1] - t[k] - api_time[k]` (floored at 0; `agentic_replay.py:1540-1571`). A tree idle for 300 s is fast-forwarded.
The 10 s system-idle cap never fired (jumps = 0 in both runs). At the warm-up handoff, each lane's first scored request
is placed on its tree's replay clock, so a lane whose next turn is more than 300 s away fires at the 300 s tree cap.
Both runs log the same first-request spread (69,244 s, seed 42): the scored schedule is the same for every server.

| measured | GLM j40 | Ergo j382 |
|---|---|---|
| applied gap between consecutive main turns | mean **17.7 s**, p50 1.6, p90 38.9, max 301 (n = 122) | mean **2.0 s**, p50 0.9 (n = 12) |
| same pairs in the corpus (end-to-start, capped at 300 s) | 17.7 s; applied - recorded p50 0.00 s, p90 0.01 s | 2.0 s |
| all consecutive turns, including subagents | 6.7 s (n = 389) | 1.3 s (n = 58) |
| Little's law: 32 / (requests/s) - mean latency | 32 / 0.489 - 51.3 = **14.1 s** | 32 / 0.091 - 149.2 = 203 s (**not think time**) |
| requests completed / still in flight at the cutoff | 451 / 29 | 84 / **36** |
| mean in flight: completed requests / never-completed requests (est.) | 25.1 / ~3 | 13.5 / **~17** |

So the think time is ~2-18 s per turn (operator: ~14 s). The 203 s was a Little's-law residual over completed
requests only. In j382, ~17 requests on average sat in Ergo and never completed:
- **The 300 s burst.** 18 lanes fire together at the tree cap (j382 rids 388-407). Ergo never scheduled them in their
  626 s. Later rids were admitted ahead of them under `admit_hit_first` + `admit_skip_s 600`; these lanes had been idle
  for 300 s, so their prefixes were the LRU-coldest.
- **What the burst is worth.** In j40 the same 19 requests carry **4.09 M prompt tokens**: mean ISL 216k, up to 693k,
  ~115k uncached, ~20k output. That is more than j382's entire scored total (3.81 M).
- **The handoff wait.** About 20 % of lane time goes to it, the same for every server.

**Corrected ceiling.**
- **The harness does not bind below ~1,000-2,500 tok/s/chip.** GLM j40 measured 2,551 on this schedule at 51 s mean
  latency. A Little's-law demand fit at j40's mix gives about 168k / (L + 14.6 s) tok/s/chip: 2,560 at 51 s, 1,470 at
  100 s, 1,020 at 150 s. This is an estimate.
- **Ergo is bound by its own device.** In j382 the device was 100 % busy: prefill 45 %, decode 35 %, host gap 20 %,
  with a standing queue. So the levers are priced as device seconds per request.
- **The mix of completed requests depends on latency.** Slow j382 completed mostly subagent turns (ISL 45k, 8.5k
  uncached, OSL 241). GLM j40 also completed the big main turns (ISL 84k, 6.6k uncached at 92 % reuse, OSL 481).
- **The metric counts cached prompt tokens,** so a faster server earns more per device second. This holds only if
  reuse holds on the big contexts:
  - with j382's per-kind reuse (main 68 %, sub 87 %), j40's mix is 18.2k uncached per request, or 256/chip: no gain;
  - at ~92 % reuse the same mix gives 389/chip at today's step costs.

**(2) Levers, stacked; tok/s/chip.**
- **Device costs used,** all from j382's scored window: prefill 0.568 ms per uncached token (1-group steps 1,211 tok/s;
  4-group SP 3,549 tok/s); decode 181 ms per step at 13.6 rows; host gap 82 ms per decode step and 67 ms per prefill
  step.
- **"j382 mix"** prices the requests j382 completed.
- **"fast mix"** prices GLM j40's requests (84k metric tokens, 6.6k uncached and 481 output per request).
- **The realized number lies between the two columns.** It moves toward the fast mix as latency falls.

| lever (cumulative) | j382 mix | fast mix | kind |
|---|---|---|---|
| today: BF16 2050, host 12,288, block 1 | **257** (measured) | 256 (BF16 reuse) | measured / estimate |
| + FP8 3900 with the write fix (decode +2 %) + host 24-32k pages + kv_split_from below 262144 (~3.8 M HBM KV tokens) | 283 (81 -> 85 % read, the window's theoretical maximum) | 389 (18.2k -> 6.6k uncached per request) | prediction (bound at the j382 mix) |
| + SP prefill for prefix-hit follow-ups longer than one chunk (70 % of j382's scored prefill steps ran on 1 of 4 groups: 273 s at 1,211 tok/s) | 332 (prefill 2,620 tok/s) | 434 | prediction; bound: everything at 3,549 tok/s |
| + block-16 multi-row decode (181 -> ~70 ms per step at 14 rows) | 463 | 651 | prediction (60 ms: bound) |
| + host gap: af970b5 (schedule() 26.2 -> 2.9 ms in replay) + ERGO_STEP_DELTA (rank-0 bcast 2.3 ms, 18 KB pickles) | 513 | 738 | prediction (gap 82 -> ~57 ms; not yet measured on device) |
| **combined, prediction** | **~510** | **~740** | |
| the rest of the ~95 ms gap found (down to C1's ~3 ms) | 663 | 1,021 | bound for that piece |
| **all levers at bound** (SP 3,549 tok/s, 60 ms decode, 3 ms gap) | **778** | **1,198** | bound |

**Ranked:**
1. **Block-16 multi-row decode:** +27 % alone at the j382 mix; +50 % stacked at the fast mix. It is also the ITL lever:
   0.49 -> ~0.2 s with the gap fix.
2. **FP8 3900 + host 24-32k + lower kv_split_from:** +10 % at the j382 mix (a bound); +52 % at the fast mix. It is the
   precondition for the fast mix, and for the 300 s burst's 4.1 M tokens.
3. **Host gap:** af970b5 +6 % (prediction). The other ~70 ms of the gap is not attributed yet: worth up to +23 % alone,
   or 738 -> 1,021 stacked (bound). It needs a device step trace with af970b5.
4. **SP for hit follow-ups:** +18 % alone (bound +24 %); +12 % stacked at the fast mix.
5. **ERGO_STEP_DELTA:** +1 % (bound +3 %, at long contexts where the page tables grow the pickle).
6. **decode_target_ms 600 / 400 / 300:** ~0 / -5 to -10 % / -10 to -20 %. Fewer rows per decode step on a saturated
   device; it is an ITL knob only.

**What 1,000 and 2,000 tok/s/chip need** (fast mix, 84k metric tokens per request):
- **1,000 = 5.3 s of device time per request:** SP-hit prefill at the SP rate (2.1 s), block-16 at ≤ 60 ms (2.2 s), a
  gap ≤ 25 ms per step (0.9 s), and ~92 % reuse.
- **2,000 = 2.6 s per request:** prefill ≥ 5.5k tok/s effective (1.6x today's SP rate), decode ≤ 2.5 ms of device time
  per token (35 ms per step at 14 rows, or 70 ms at 28 rows), and a gap ≤ 5 ms.

**(3) v10.3 conclusions rechecked.**

| v10.3 claim | status |
|---|---|
| think time is 58 % of the lane cycle; ~440 tok/s/chip cap | **withdrawn** (above) |
| host gap + (d) + (e) gives +35-45 %, then the lane cycle binds | **replaced**: about x2 (j382 mix) to x2.9 (fast mix) predicted, with no harness cap below ~1,000-2,500 |
| (a) decode priority ~0 % | **holds, for a different reason**: the saturated device (fewer rows per decode step), not the cap. New: the 926 s cutoff makes ITL matter. A long-output request still decoding at the end scores nothing (j382: 11 admitted requests unfinished; the burst's mean OSL is ~1,050, ~515 s at today's ITL). The ITL lever is block-16 plus the gap fix, not decode_target |
| (b) dedupe and (c) long-context prefill ~0 % on the scored phase | **holds**: at the fast mix there are 9 requests ≥ 300k, but only 29k uncached tokens (≤ 1-2 %) |
| (f) MoE prefill +2 % | holds |
| warm-up shortening | unaffected |

**New, not priced: scored-phase admission starvation.** Under `admit_hit_first` + `admit_skip_s 600`, the 300 s burst
waited its whole 626 s unscheduled. A request skipped for more than ~300 s cannot finish inside a 926 s window.
- For the scored phase, cap the skip at ~120 s or add age priority.
- The gain depends on the capacity lever: the burst lanes' prefixes had been evicted after 300 s idle, so the
  `host_evict=mru` knob from ff196f1 is relevant.

## v10.3 (2026-12-05): j382 against the v10.2 prediction; warm-up miss attributed; scored-C32 levers re-ranked

_Corrected by v10.4: the ~203 s think time, the session-cycle split and the ~440 tok/s/chip cap below are wrong._

j382 (measured, scaffold): v1cpsg-c32 BF16 2050 + sp_oldest + admit_skip_s 600 + admit_hit_first + host 12,288, main
54384ac, a valid AgentX C32 run. Analysis of its step trace and export:
`.vibesys-state/.artifacts/ergo-bringup/j382/01-command/c32/run/`.

| | v10.2 prediction | j382 measured | miss |
|---|---|---|---|
| scored tok/s/chip | 276 (228-312, sim) | **256.4** | **-7 % (inside the seed range)** |
| warm-up | 2,840 s (event model) / 2,370-2,620 s (sim) | **6,579 s** | **x2.3** |
| round 1 (cold primers) | 1,928 s (event model) | 1,875 s | -3 % |
| warm-up follow-ups reusing a prefix | 266 / 266 | 161 / 284 (57 %; 35.8 M of 56 M tokens) | |

**(1) Warm-up miss attributed.** Measured: 16.5 M prefill tokens in 6,579 s (2,510 tok/s); modeled: ~8.9 M at ~3.1k tok/s.
Excess of ~3,740 s, by cause:

| cause | share |
|---|---|
| prefix reuse below the model: the host tier fills (11.6-11.8k of 12,288 pages per group used); the event model reused whole prefixes, the engine only 57 % (all-or-nothing hits in the model) | ~45 % |
| back-to-back recompute of the same 645-706k prompt (rids 84 -> 85, 342 -> 349 -> 352: 2.1 M tokens, ~13 % of warm-up tokens). Sequential, not concurrent: the follow-up does not find the just-finished prompt's pages | ~20 % (~770 s) |
| long-context chunk cost: steps at >= 300k context take 1.47-1.55 s against 1.02 s short; 2,410 s of prefill ran there | ~22 % (837 s) |
| group assignment: 4 groups busy on 60 % of prefill time, vs ~85 % in the model | ~10 % |
| 354 harness requests vs 307 in the model trace (live sub-agent primers, recycled lanes) | rest |

**Scored window (926 s): the session cycle and the device timeline.**

| per request (84 completions) | mean | share of the lane cycle |
|---|---|---|
| tool / think time (harness replay, capped) | ~203 s (inferred) | ~58 % |
| decode phase (OSL 241 x ITL 0.49 s) | 118 s | 33 % |
| TTFT (admission + prefill) | 31 s | 9 % |

| device timeline (926 s) | seconds | share |
|---|---|---|
| decode steps (1,782 x 179 ms, 14 rows, block 1) | 321 | 35 % |
| prefill steps (521 x 0.81 s; 350 of them with 1 group busy; no prompt >= 300k) | 420 | 45 % |
| **host gap between steps (~100 ms on every step; C1 runs 3 ms)** | 186 | 20 % |
| idle | ~0 | |

So in the scored window the node is saturated with no idle (11.0 s of device + host per completed request).
Decode ITL (0.45 s p50 / 0.71 s p90) is long because each decode step is followed by a ~0.9 s prefill step + gaps whenever a
prefill is pending. The lane cycle is still dominated by the harness's tool time: even at zero device time the cycle
caps C32 at ~32 / 203 s, **~440 tok/s/chip at this window's ISL (bound)**.

**(2) Scored-C32 levers, ranked.** The ServingStudio sim cannot match the engine's partial prefix reuse or
`admit_hit_first` (its follow-up hits are all-or-nothing and FIFO, `runs/v103*`), so this ranking uses an analytic
saturation / lane-cycle model on j382's measured window.

| lever | scored tok/s/chip | kind | basis |
|---|---|---|---|
| host gap per step 100 ms -> ~10 ms (C1-like scheduler) | **+15-20 %** (bound +24 %) | prediction | -2.0 s of the 11 s per request |
| (d) multi-row fix: block 16 decode at C32 (179 -> ~70 ms per step at 14 rows) | **+10-15 %** (bound +16 %) | prediction | -1.3 s per request; ITL -0.11 s |
| (e) FP8 3900 with the KV-write fix (decode +2 %) | **+10-20 %** (sim bound +60 %) | prediction | x1.9 capacity removes recompute misses (mean uncached 8.5k vs median 1.5k per turn) |
| (f) MoE prefill -0.5 ms per layer | +2 % | prediction | -31 ms per prefill step = 16 s of 926 |
| (a) decode priority (decode step every prefill chunk / decode rides prefill) | **~0 %** on tok/s (the node is saturated); ITL p90 0.71 -> ~0.4-0.5 s; TTFT up | prediction | moves work, does not remove it |
| (c) faster 600k+ prefill steps | 0 % scored (no >= 300k prefill in the window); warm-up -837 s (bound) | bound | |
| (b) in-flight / back-to-back prefill dedupe | ~0 % scored; warm-up -20 % (scaffold replay: 8,480 -> 6,727 steps; ~770 s here) | prediction | |
| host gap + (d) + (e) | **+35-45 %** (~350-370 tok/s/chip), then lane-cycle-bound (tool time) | prediction | |

**scaffold's `decode_target_ms`** (n decode steps per prefill step when a prefill is pending; j382 step times, 0.28 s
per decode step with its gap, 0.89 s per prefill step with its gap):

| target | n | per-token time while a prefill is pending | tok/s |
|---|---|---|---|
| 600 ms | 2 | ~0.72 s (from 1.17) | ~0 % |
| 400 ms | 4 | ~0.50 s | -5 to -10 % (prefill backlog) |
| 300 ms | 7 | ~0.41 s | -10 to -20 % (TTFT and admission grow) |

Same in FP8. It is an interactivity knob, not a throughput one, while C32 is saturated; pair it with the host-gap fix.

**(3) Shortening the warm-up within the contract.** The harness fixes the warm-up: 34 snapshot primers plus 10 more
1-token requests per lane, under the task's pinned command. So the warm-up can only shrink by doing the same requests
faster. Estimates from 6,579 s:

| change | warm-up |
|---|---|
| dedupe / reuse the just-finished prompt | ~-770 s to -1,300 s (scaffold replay -20 %) |
| larger effective host tier (16,384 pages; replay: 25 / 31 round-2 hits vs 21) | ~-500 to -1,000 s |
| long-context steps at short-context cost | -837 s (bound) |
| MoE prefill -0.5 ms per layer | -167 s |
| **all of the above** | **~3,000-3,500 s** |

Round 1 (the cold primers, ~6.6 M tokens) stays at ~1,875 s unless cold prefill itself gets faster. A C32 device run
then costs ~1.1-1.3 h instead of ~2 h.

## v10.2 (2026-12-05): C32 warm-up (j372) reproduced; scaffold knobs priced; run length per config

Two models, both on `~/ergo-sim-runs/agentx` (no device jobs): (a) ServingStudio (sim @ 5840da44; FIFO head-of-line
admission like the engine; prefill either one chunk per DP group or one request split over all groups; LRU host tier),
with the harness warm-up now modeled as in agentx-harness 1.0.13 (each lane's primer at t*, then 10 more 1-token turns
per lane; `conv.py --warm-followups 10`; `tools/warmonly.py`, `tools/scenario.py`); (b) a discrete-event model of
the engine's warm-up (`tools/warmdes.py`) for what the sim's worker lacks: per-DP-group request ownership, SP only for
a lone prefill, harness rounds (turn k + 1 of every lane released when the slowest lane's turn k returns),
`admit_skip_s`, `admit_hit_first`; prefill steps by busy-group count from j372 (1.07 / 0.94 / 0.97 / 1.09 s for
1-4 groups). Capacities: BF16 v1cpsg 2050 pages = 1.44 M global-KV tokens (scaffold); FP8 v1cpsg8 3900 = ~2.74 M (page
ratio); host tier 4,096 pages per group = ~2.1 M tokens, 12,288 = ~6.3 M. BF16 split decode = v1cp's (j372 bench);
FP8 split decode +50 ms (j364). Runs: `runs/w2_*` (sim warm-up), `runs/v102_*` (sim full scenario), DES table
`warmdes_matrix.txt`.

**(1) j372 reproduction (prediction vs measured).**

| | j372 measured | sim | DES |
|---|---|---|---|
| prefill tok/s over the warm-up | 2,338 | 2,580 (+10 %) | 2,656 (+14 %) |
| returned at 90 min | 82 / 354 (23 %) | 76 / 307 (25 %) | 72 / 307 (23 %) |
| round 1 (all primers) done | 2,735 s | | 2,490 s (-9 %) |
| warm-up end | not reached | 27,500 s (7.6 h) | 26,700 s |
| prefix hits | 4 / 84 | 0-6 / 266 | 0 / 266 |

The ~1,700 s estimate earlier was missing three things:
- **The 320 follow-up turns.** The model sent only the 32 primers, not the 10 further 1-token turns per lane.
- **Reuse collapses.** Under FIFO head-of-line admission with 1.44 M tokens of HBM KV and a 2.1 M-token host tier, every follow-up queues behind cold prompts and loses its prefix. Each one then recomputes a ~200k prompt: 71 M tokens of warm-up instead of ~9 M.
- **Most DP groups idle.** The engine prefills one request per DP group (SP only for a lone prompt), so only ~2 groups are busy on a typical step. The old model always split every chunk over all 4 groups.

**(2) Knobs, warm-up end (DES, 307 warm-up requests).**

| knob (alone, then combined) | BF16 2050 | FP8 3900 |
|---|---|---|
| j372 baseline (SP lone, FIFO, host 4096) | 26,700 s | 21,900 s |
| sp_oldest | 20,600 s | 20,600 s |
| admit_skip_s = 600 | 26,300 s | 21,100 s |
| admit_hit_first | 16,800 s | 11,900 s |
| host 12,288 pages per group alone | **3,800 s** | **3,600 s** |
| sp_oldest + skip + hit_first (host 4096) | 15,000 s | 12,000 s |
| **sp_oldest + skip + hit_first + host 12,288** | **2,840 s** | **2,890 s** |
| same with host 16,384 | 2,840 s | 2,890 s |

The host-tier size is what decides whether a C32 run can finish its warm-up. Once the host tier holds every lane's
history, reuse works and the follow-ups cost almost nothing. Round 1 (32 cold primers, ~6.6 M tokens) then bounds the
warm-up at ~1,930 s with sp_oldest, or ~2,490 s with SP lone.

**(2) Scored phase (sim, full scenario).** Admission is FIFO here: skip and hit_first are not in the sim.

| config | warm-up (T0) | tok/s/chip | label |
|---|---|---|---|
| any config with host 4,096 per group | 19,600-27,200 s | 0-12 | prediction |
| BF16 + SP lone + host 12,288 | 2,760-3,440 s | 169 (140, 199) | prediction |
| BF16 + sp_oldest + host 12,288 | 2,370-2,620 s | 276 (228, 312, 287) | prediction |
| FP8 + SP lone + host 12,288 | 2,420-2,710 s | 300 (359, 240) | prediction |
| **FP8 + sp_oldest + host 12,288** | 2,370-2,620 s | **440 (325, 510, 484)** | prediction |

Scored rates are low because C32 stays admission-bound in the window (1.44-2.74 M HBM tokens against ~7 M of live
context); FP8 gains +60 % over BF16 despite its +50 ms decode.

**(3) Run length** = service ready (~300 s) + warm-up + 900 s profiling + 30 s grace:
- any config with host 4,096 per group: 6-8 h. **Not measurable in a 2 h run.**
- host 12,288 with sp_oldest (+ skip + hit_first): warm-up 2,400-2,900 s, so the run takes **~60-70 min**. It fits a 2 h device run with margin.
- host 12,288 with SP lone: 2,400-3,400 s, so ~60-80 min.

Ranked recommendation for the next C32 device run:
1. **FP8 v1cpsg8 3900 + sp_oldest + admit_skip + admit_hit_first + host 12,288**: ~440 tok/s/chip, ~65-70 min run.
2. **The same in BF16 2050** (scaffold's planned j-run): ~276 tok/s/chip, same run length.

Both must have the 12,288-page host tier. Without it, C32 is not measurable at all.

## v10.1 (2026-12-05): C32 levers re-run with j364's gated-split FP8 decode cost

j364 (device): v1cpsg8-c32 FP8 3900 pages at B8 x 4 block 1 = 218.7 / 216.6 ms per step at 8k / 128k vs 169.2 / 163.6
for v1cp-c32 BF16 2050; the +50 ms is all global CP attention (8 KV stripes + FP8 dequant), even without split pages.
Sim @ 5840da44: per-layer decode overhead re-fitted (1.66 ms, 169.3 ms at 8k), the split layout charged +3.1 ms per
global layer and no FP8 byte saving in the attention core (dequant offsets it) -> 218.9 / 218.0 ms (8k / 128k, sim)
vs 218.7 / 216.6 measured. BF16 gated split assumed to cost the same until j372. Runs `runs/v10b_*`, specs
`batch18.txt`, summary `v10b_summary.txt`. Simulated, proxy.

| C32 layout (current profile otherwise: block 1, no DSPARK) | global-KV capacity | decode step (AgentX, sim) | tok/s/chip |
|---|---|---|---|
| v1cp-c32 BF16 2050 (today) | ~1.05 M tokens | 181 ms | **94** (4 seeds, 38-118) |
| **v1cpsg8-c32 FP8 3900 (gated split, j364 cost)** | **~4.0 M (x3.8)** | 251 ms (+70 ms; global attention 90 ms) | **274** (4 seeds, 195-324) |
| same, pair work skipped for rows that do not need it (bound: split extra = 0) | ~4.0 M | 201 ms | 353 (s42/1; +12 % vs 314 on those seeds) |
| BF16 gated split 2050 (cost assumed = FP8's) | ~2.1 M (x2) | 245 ms | 179 (s42/1; +63 % vs 110) |
| FP8 split, extra 6.2 ms per global layer (2x j364) | ~4.0 M | 301 ms | 256 (s42/1) |
| FP8 split, extra 9.3 ms per global layer (3x j364) | ~4.0 M | 350 ms | 240 (s42/1) |
| FP8 split + per-row folds + skip padded rows | ~4.0 M | 218 ms | 343 (s42/1) |
| FP8 split + block 16 + pipelining | ~4.0 M | 135 ms | 465 (s42/1) |
| **FP8 split + block 16 + pipelining + folds / skip-pad** | ~4.0 M | 103 ms (global attention 57) | **481** (4 seeds, 325-546) |
| same with the pair work skipped | ~4.0 M | 53 ms | 782 (s42/1; +44-63 %) |
| v1cp BF16 + block 16 + pipelining + folds / skip-pad (no capacity change) | ~1.05 M | 48 ms | 367 (s42/1) |

**Capacity vs step cost:** at block 1 the split layout's x3.8 capacity outweighs its +70 ms step by ~x2.9 (C32 is
admission-bound: queue wait p50 1830 s -> 496 s); the throughput falls only slowly with the extra (314 -> 256 -> 240 for
1x / 2x / 3x the j364 extra), so the **break-even against today's layout lies beyond ~30 ms per global layer (decode
step ~0.65 s), out of reach**. Once block 16 + pipelining shrink the rest of the step, the split's global attention is
the largest decode cost (57 of 103 ms) and **skipping the pair work recovers +44-63 % (481 -> 782)**: worth doing right
after the multi-row fix. With the split in, prefill is ~45 % of the C32 wall at block 1.

## v10 (2026-12-05): DSPARK in the sim, j357 reproduced, bottleneck attribution for C1 and C32

Simulated except where marked measured. Sim `trn2-ergo` @ ff04cfa0 (pushed): new arch `ergo_neuron_fp8_speculative`
(DSPARK: the k + 1 verify rows sit one per DP group, so the device shape is the 1-token step's; per verify step the
measured verify excess and the drafter are added; per-request chain acceptance from the trace); speculative worker
with the host tier; decode knobs for per-layer regions (C32 block 1) and MoE row slope. Runs
`~/ergo-sim-runs/agentx/runs/v10_*`, specs `batch17.txt`, summary `v10_summary.txt`, attribution
`runs/v10_*/attrib.json` (`tools/attrib.py`), micro-calibration `~/ergo-sim-runs/v10/micro*`, acceptance distributions
`~/ergo-sim-runs/v10/accept_j357*.json`. No device jobs. Note: C1 seeds 42 and 1 produce the same trace (C1's
8 entries), so C1 has two distinct samples (42, 2).

**Calibration (decode_bench):** C1 B1 8k block 16 serial 44.6 ms sim vs 44.5 measured (j356); DSPARK verify S = 4
54.4 / 56.5 ms at 8k / 128k vs 54.3 / 56.7 (j356); C32 block 1 B8 x 4 at 8k 162 vs 162 (j322), 1 / 4 short
sequences 153 / 154 vs 136 / 154 (j338 service). Prefill (nki2 per-layer SP): 1.10 s per step vs 1.01 s (j357).
**Acceptance:** j357's steps give a mean advance of 3.07 tokens per verify step, distributed 19 / 13 / 10 / 58 % over
1-4 (matches a per-draft p of 0.83); the sim draws each request's p from j357's per-request ITLs (separately for
outputs below / above 200 tokens: short outputs accept less, AL 2.5 vs 2.9).

**C1 reproduction (j357, measured):** P90 interactivity sim 27.6 / 30.5 vs **29.3** (-6 / +4 %); median 37.0 / 36.4
vs 37.9; TPOT (ITL) p50 27.0 / 27.5 ms vs 26.4; verify step + gap 66.9 vs 72 ms (-7 %); TTFT p50 1.17 vs 1.74 s
(-33 %) and p90 2.4 vs 4.2 s: the sim lacks the frontend / prefix-match time of ~350k-token prompts (~0.5 s).

### C1 attribution (per output token, j357 workload, DSPARK n = 3)
| component | ms / token | share | basis |
|---|---|---|---|
| MoE (EP64 NKI decode, dispatch + combine included) | 9.9-10.3 | 42 % | measured 0.45 ms/layer (j238, ctile 2 j350) |
| service overhead per verify step (6.7 ms) | 2.2 | 9 % | measured (j357 short records - j356 bench) |
| verify-row excess (5.3 ms / step) | 1.7 | 7 % | derived (j356 verify - 1-token - drafter) |
| drafter (4.5 ms / step) | 1.5 | 6 % | measured (lead / j351-j355) |
| inter-step host gap (3 ms) | 1.0 | 4 % | measured (j357 steps) |
| launch not hidden (1.5 ms) | 0.5 | 2 % | fit (j356 serial - pipelined) |
| global attention (~350k context) | 2.3 | 10 % | j178 fold model |
| local attention + projections | 1.7 | 7 % | j178 / j256 |
| embed / head / attention collectives / skew | 2.1 | 9 % | remainder to j356's 40 ms device step |
| **total** | **23.3-24.2** | | measured mean step 72 ms / 3.07 = 23.4 |
Wall: decode 63-71 %, prefill 4-9 %, idle (think time) 22-27 %; no KV or queueing effect (host tier unused, admission
waits ~0).

**C1 levers (P90 interactivity, seed 42 / 2; base 27.6 / 30.5):** pipelined verify (-7 ms / step) 30.8 / 34.0
(+11-12 %); acceptance +10 % 30.4 / 34.4 (+10-12 %), -10 % 25.2 / 27.5 (-9-10 %); S = 8 (k = 7 at the same per-draft
p, +4 ms verify assumed for 2 rows per group) 28.2 / 32.5 (+2-6 %; median +19 %: the P90 tail is short, low-acceptance
requests); pipelined + S = 8 31.2 / 34.4 (+13 %); prefill 2x: P90 unchanged, TTFT p50 1.2 -> 0.77 s, p90 2.4 -> 1.45 s.
Ranked: pipelined verify > acceptance (drafter quality) > S = 8 > prefill (TTFT only).

### C32 attribution (current profile: block 1 per-layer decode, no DSPARK, no pipelining, ctile 2, BF16 KV, no KV split, 2050 pages)
Prediction: **94 tok/s/chip** (4 seeds, 38-118); warm-up 1646-1860 s (2 of 4 seeds over the 1800 s grace); TPOT p50
174-204 ms; TTFT p50 13-580 s.

| per decode step (~170 ms at AgentX contexts) | ms | basis |
|---|---|---|
| per-layer region launch + sync + in-region collectives | 103 | fit: 1.55 ms x 64 layers (j322 wall - kernels) |
| MoE | 29 | measured rows |
| global attention (32 rows x the longest row's 16k folds) | 17-39 | j178 fold model |
| collectives (per-layer `a`) | 6-9 | j111-j133 fits |
| local attention + projections | 5-5.5 | j178 |
| embed / head | 3.2 | j322 |
| host gap | 3.0 | j357 |

| per wall-second of the run | ms |
|---|---|
| decode: region overhead / MoE / global attention / collectives / other | 426-521 / 122-147 / 84-163 / 25-45 / 50-55 |
| prefill | 132-205 (13-21 %) |
| idle | ~0 |
| **KV capacity** | admission wait p50 1700-1760 s (mean 1220-1520 s) for requests arriving in the window: ~1 M tokens of global KV hold ~4-5 mean-length sessions |
| host tier | 0.17 GB/s offload + reload (< 1 % link use): negligible |

**C32 levers (seeds 42 / 1; current 110 on those seeds):** block 16 + pipelining (needs the multi-row fix) **247
(+124 %)**; gated KV split **223 (+103 %)**; FP8 KV **187 (+70 %)**; per-row folds + skip padded rows 110 (+0 %,
TPOT -20 %); **all four 759** (4 seeds, 623-946); all + DSPARK at C32 970. With all four, prefill is 71 % of the C32
wall (nki2 per-layer, ~3.6k tok/s): prefill throughput is the next C32 lever.

**Frozen predictions v10** (proxy; C1 decode residual -6 / +4 % on P90 interactivity): C1 current main 27.6-30.5
P90 interactivity; with pipelined verify 30.8-34.0. C32 current profile 94 tok/s/chip; all four C32 levers 759.
Command: `cd ~/ergo-sim-runs/agentx && python3 tools/batch.py batch17.txt 45`.
Untrusted: the per-layer region overhead (one fit), the S = 8 verify cost, DSPARK at C32 (verify cost assumed equal to
C1's), uniform expert routing, the frontend time missing from TTFT.

## v9 (2026-12-04): decode rebuilt from measured pieces; j232 reproduced; current-main predictions

Simulated, proxy except where compared (sim `trn2-ergo` @ 9ef301ee; runs `~/ergo-sim-runs/agentx/runs/v9_*`, specs
`batch16.txt`, summary `v9_summary.txt`; decode micro-reproductions `~/ergo-sim-runs/prefill/dec*`). No device jobs.

**(1) Decode model (per step), from the pieces:** NKI decode MoE 0.48 ms/layer (C1) / 0.58 (C32) in chained blocks
(j226/j238) x 63; local attention (j256 core 0.036 / 0.073 ms + the j10 projection constants) x 48; global attention
by the j178 fold model x 16; collectives in-region (j111/j129/j133 `a` per layer, `b` per region scaled x0.75 to
match j239's block 16 -> 64 delta of 8 ms); embed region 6.2 ms (C1, fitted to j239 device; the block=1 split's
12.6 ms is sync-inflated) / 34 ms (C32, as measured); host per region from the GLM fit; **C32 needs an unattributed
70 ms of device per step** to reach j239's 150-222 ms (B8 x 4 at 8k; the pieces sum to ~116 ms) - the largest
unknown in the C32 decode step. Prefill on current main = nki2 + 2-layer blocks: the nki2 MoE term is fitted to
j242's 3,273 tok/s at cold 64k (7.9 ms/layer/step, vs the 3.5-4 ms estimate).

| check (C1 block 16 unless noted) | sim | measured | residual |
|---|---|---|---|
| decode_bench C1 B1 8k, device per step | 69.4 ms | 68 (j239) | +2 % (embed fitted) |
| decode_bench C1 block 64, device | 58.7 ms | 60 | -2 % |
| decode_bench C32 B8x4 8k, device | ~186 ms | 150-222 | by construction (unattributed term) |
| **j232 C1 AgentX: ITL / TPOT p50** | **69.2-70.3 ms** | **71.4** | **-2 to -3 %** |
| j232 ITL p90 (as p90 TPOT) | 70.3-74.9 ms | 78 | -4 to -10 % |
| j232 engine decode step p50 | 69.3 ms | 67 | +3 % |
| j232 prefill step p50 (torch prefill) | 3.42 s | 2.36 | **+45 %** (the sim's torch-prefill step is the j186 SP shape; j232's prefill is cheaper per step) |
| j232 TTFT p50 / p90 | 3.5-13.7 / 43-71 s | 5.2 / 9.25 | p50 within the spread; p90 badly over (subagent prefills queue behind 3.4 s steps) |

**(3) Predictions for current main** (NKI decode MoE, nki2 + block-2 prefill, decode block 16, host threads fixed;
C32 4 seeds, C1 2 seeds):

| | BF16 KV | FP8 global KV |
|---|---|---|
| C1 TPOT p50 / P90 interactivity | 69.5-70.3 ms / 13.9-14.1 | **68.0-68.4 ms / 14.3-14.4** |
| C32 tok/s/chip (mean, range) | 212 (141-317) | **359 (265-503)** |
| C32 32-lane warm-up | 2110-2376 s: **exceeds the 1800 s grace** | same |
| C32 TTFT p50 / TPOT p50 | 90-478 s / 236-330 ms | 147-388 s / 242-457 ms |

**Levers, ranked** (FP8 KV; C1 2 seeds - stable; C32 seeds 42/1 against FP8 main's 449 on the same seeds - within
the ~+-15 % noise unless stated):

| lever | C1 TPOT p50 | C1 P90 intvty | C32 tok/s/chip | note |
|---|---|---|---|---|
| host threads (ERGO_STEP_THREADS=1, done) - what the stall would cost | 105 ms (+37) | 9.2-9.5 | 351 | already fixed: the largest decode lever so far |
| **whole-step decode region (block 64)** | **60.0-60.4 ms (-8)** | **16.2-16.4** | 345 | the next C1 lever |
| fused local block (local attention + projections x0.5, bound) | 65.6-66.0 (-2.4) | 14.8-15.0 | 366 | |
| C32 global-attention table (skip padded rows + per-row folds) | 67.1-67.2 (-1.1) | 14.6 | 436 | |
| KV capacity: FP8 KV (vs BF16) | -1.7 ms | +0.3 | **+69 % (212 -> 359)** | the largest C32 lever |
| KV capacity: reclaim 1 GB/core of pages | - | - | 424 | |
| C32 unattributed device term halved (bound) | - | - | 440 | find where the 70 ms/step go |
| all of the above | 56.8 ms | 17.4 (s42) | 452 | |

Reading: C1 is decode-step bound and the sim now reproduces it within 2-3 %: whole-step region first (-8 ms),
then the local block and attention table (-3.5 ms together). **C32 cannot produce a valid run on current main**:
the 32-lane cold warm-up takes 35-40 min against the 1800 s grace (prefill ~30 % short), and during the run its
TPOT is dominated by 1.5 s prefill steps interleaved with ~200 ms decode steps; FP8 KV is the one decode-side lever
clearly above the noise. Next C32 work: prefill speed (nki2 MoE at its 3.5-4 ms estimate would bring the warm-up
to ~1450-1600 s, v8), then the unattributed 70 ms per C32 decode step.

**Frozen predictions v9** (no device residual for C32; C1 decode residual -2 to -3 %): C1 on current main, FP8 KV:
TPOT p50 68.2 ms, P90 interactivity 14.3-14.4; with the whole-step region 60.2 ms / 16.2-16.4. C32 current main
FP8: 359 tok/s/chip (4-seed mean) with an over-grace warm-up; BF16: 212. Command: `cd ~/ergo-sim-runs/agentx &&
python3 tools/batch.py batch16.txt 41`.

## v8 (2026-12-03): prefill recalibrated on j186/j196, FP8 global KV (approved), 3800-page pools

Simulated, proxy (sim `trn2-ergo` @ e8e82748; runs `~/ergo-sim-runs/agentx/runs/v8_*`, specs `batch15.txt`, summary
`v8_summary.txt`; cold-prefill checks `~/ergo-sim-runs/prefill/cal8*`). No device jobs.

**(1) Prefill model, now from measured pieces (replaces the v5 fitted constants):** torch prefill MoE 26.5 ms per layer
per step for 4 x 1024 gathered rows (6.47 ms per 1k gathered rows, flat in real rows: SPMD pads the gather), launch /
host 4.5 ms per region x 194 regions per step (per-layer prefill: ~3 regions per layer), fixed global-layer CP work 18
ms per 1024-token chunk (cp_pre_out + chunk + qkv), local prefill 2.6 ms per layer, CP prefill overhead 1.0 (the slope
from the j10 fit). Check against device: seed (1 of 4 groups busy) **331 tok/s at cold 64k (measured 326)**, step
3.17 s at the 315k prompt (measured 3.03-3.17 s at priors 0-300k); **SP 1312 tok/s at cold 64k (measured 1285)**;
at a 300k prior SP measures 1147 tok/s (3.57 s, 338 launches) where the sim gives ~1280: SP is ~10 % optimistic at
long priors. nki2 prefill MoE = 3.75 ms per layer per step (the moe agent's 3.5-4 ms estimate; option-A kernel alone
0.88 ms at T 1024). Block prefill regions assume nki2 (torch-MoE blocks are a dead end, j196: block 16 does not
load, block 4 runs 2.6 s per region).

**(2)+(3) Predictions** (C32: 4 seeds where marked*, else seeds 42/1; C1: seeds 42/2; warm-up = 32 cold lanes, the
harness allows 1800 s). Pools: v1cpsg at 3800 global + 128 local pages per rank (weights 17.72 GiB): ~2.7 M tokens
of global KV in BF16, ~5.3 M in FP8.

| step | config (cumulative) | C32 warm-up s | C32 tok/s/chip | C32 TTFT p50 s / TPOT p50 ms | C1 TPOT p50 ms | C1 P90 intvty | C1 warm-up s |
|---|---|---|---|---|---|---|---|
| L0 | next seed: SP + torch MoE + per-layer prefill, BF16 KV* | **4786-5349 (fails the grace)** | 145 (66-222) | 98-589 / 169-555 | 51-65 | 18.1 / 2.9 | 245-266 |
| L0 | same, FP8 global KV* | 4786-5349 (fails) | 88 (5-162) | 175-731 / 223-3243 | 49-54 | 18.7 / 2.9 | 245-266 |
| L1 | + nki2 prefill MoE, FP8 | 2636-2912 (fails) | 288 | 232-278 / 391-522 | 49-52 | 18.7 / 7.0 | 143-156 |
| L2a | + 4-layer prefill blocks, FP8 | **1447-1609 (fits)** | 760 | 111-124 / 184-207 | 49-51 | 18.7 / 14.7 | 87-95 |
| L2b | + 16-layer prefill blocks, FP8 | 1366-1520 (fits) | 796 | 106-123 / 180-186 | 49.2 | 18.7 / 18.3 | 83-91 |
| L3 | + skip padded decode rows, FP8 | 1366-1520 | 822 | 104-116 / 171-180 | 48.0 | 19.0 / 18.6 | 83-91 |
| L4 | + per-row folds, **FP8*** | 1366-1549 | **826 (668-938)** | 32-203 / 157-187 | 48.0 | 18.9 / 18.6 | 83-91 |
| L4 | same, **BF16 KV*** | 1366-1549 | 489 (300-611) | 250-458 / 109-142 | 48.6-48.7 | 18.6 / 18.3 | 83-91 |
| L5 | + C1 whole-step decode region, FP8 | | | | **37.3** | **23.8 / 22.3** | 83-91 |
| L5 | same, BF16 | | | | 38.0 | 23.2 / 22.7 | 83-91 |

Reading:
- **Prefill is the gate.** With torch MoE (L0, L1) the 32-lane cold warm-up needs 45-90 min and fails the harness's
  1800 s grace, and C32's decode steps carry ~3 s prefill steps (TPOT 0.2-3 s). **nki2 + prefill blocks (4 or 16)
  is the first change that makes a valid C32 run possible** (warm-up 23-27 min).
- **FP8 global KV is worth +69 % on C32 once prefill is fixed** (826 vs 489 at L4). Before that it does not help
  (L0: more admitted requests just queue more prefill into the decode steps). It is neutral for C1 (-0.6 ms).
- Skip padded rows and per-row folds add ~+4 % on C32 at this capacity; block 16 vs 4 +5 %.
- C1: P90 interactivity ~18.3-19 tok/s from L2b on; the whole-step decode region is the C1 lever (TPOT 48 -> 37 ms,
  P90 -> 22-24).

**Frozen predictions v8** (proxy; no Ergo serving residual; seed noise +-20-30 % on C32):
`agentx_uc_c32_tput_per_chip` next seed (L0, BF16) = 145 tok/s/chip with a warm-up exceeding the grace (invalid
run); L4 FP8 = 826 (668-938), L4 BF16 = 489; C1 P90 interactivity L0 = 18.1 (s42), L4 = 18.6-18.9, L5 = 22.3-23.8.
Command: `cd ~/ergo-sim-runs/agentx && python3 tools/batch.py batch15.txt 44`.
Untrusted: nki2 prefill MoE (estimate), block prefill regions with nki2 (not yet loaded on device), SP at long priors
(~10 % optimistic), FP8 KV decode attention modeled as half the bytes of the j178 fold model.

## Capacity levers (v7, 2026-12-03) — C32 is KV-capacity bound

Simulated, proxy (sim `trn2-ergo` @ 107258f3; runs `~/ergo-sim-runs/agentx/runs/v7_*`, specs `batch14.txt`). Base = the
v6 model (j178 fold attention, engine pools, decode buckets 8/1, v5 option-2 prefill) at **engine2's gated split
v1cpsg-c32: 2050 global pages per rank, 1.44 M tokens of global KV node-wide** (modeled as the pair KV split with a
1.87 GB/core KV budget). The C32 metric is very noisy here (TTFT 300-750 s against a 900 s window): the table ranks by
the seed-42/1 mean, with the 4-seed mean where run.

| rank | lever | kind | C32 tok/s/chip (s42, s1) | mean s42/1 | vs v1cpsg+b+c | TPOT p50 ms |
|---|---|---|---|---|---|---|
| - | unlimited HBM KV pool | **bound** | 1346, 1235 | 1291 | x3.3 | 150-157 |
| 1 | FP8 global KV (halves KV bytes) | what-if, not approved | 596, 751 | 673 | +73 % | 106 |
| 2 | reclaim the ~0.9 GiB/core unaccounted HBM (+1.24 GB/core of pages) | prediction, if reclaimable | 499, 718 | 608 | +56 % | 109-113 |
| 3 | FP8 non-expert weights (attention, shared expert, router: +0.81 GB/core of pages) | what-if, not approved | 450, 640 | 545 | +40 % | 97-103 |
| 4 | attention TP32 x CP2 (KV head over 4 ranks by context; frees 0.54 GB/core of attention weights) | prediction | 452, 619 | 535 | +37 % (warm-up 1317-1483 s) | 91-108 |
| 5 | **v1cpsg + (b) skip padded rows + (c) per-row folds** | prediction | 346, 434 (s2 138, s3 252) | 390 (4-seed 292) | - | 77-88 |
| 6 | **v1cpsg as deployed** (gated split only) | prediction | 295, 274 (s2 50, s3 70) | 285 (4-seed 172) | -27 % | 114-124 |
| 7 | v1cpsg + b + c with the host tier off | prediction | 196, 193 | 194 | -50 % | 230-282 |

**(1) Host KV tier.** Already on in every row (sim: idle sessions' KV yields to active requests and moves to the host
LRU, a later turn reloads it; this is evict-on-pressure + reload at turn start). It is worth **+100 %** (194 -> 390)
but cannot recover the capacity loss: a decoding request needs all its global KV resident, so at 1.44 M tokens only
~6-7 mean-length (219k) sequences decode at once, against 32 lanes. Priced at the measured rates (offline, j87/j91):
~0.5 GB/s offload and reload over a run (2 % / 0.5 % link use), 0.5 s per offloaded entry, 0.13 s per reload. Policy:
**write prompt pages to the host as prefill produces them (write-through)**, so evicting an idle session frees HBM
at once instead of 0.5 s later at 24 GB/s; **prefetch on turn start** (reload 0.13 s, hidden in the queue wait);
evict LRU idle sessions, never a decoding one. Evict-on-idle ahead of pressure gains nothing extra in the sim (idle
KV already yields to active demand).

**(4) Freeing HBM per core.** Per-core weights 17.6 GiB = experts 16.93 GB (fixed at 1/64 of all experts for any
EP/ETP mix) + attention 1.35 (TP16) + router 0.26 (replicated) + shared expert 0.26 + lm_head 0.07 (+ embedding on
host). Only ~1-1.5 GB/core of non-expert weights is movable: TP32 attention (-0.54, row 4), router sharded on own rows
(-0.26), FP8 non-expert weights (what-if, row 3). The unaccounted ~0.9 GiB/core (row 2) is the largest single
prediction-grade lever; every GB/core is ~1 M tokens of global KV.

**C1 whole-step region (today's engine, j178 rows):** TPOT p50 **43.2 ms** (s42 43.7, s2 42.6) vs 53.8 ms with
16-layer blocks (-10.6 ms, as v4 said); P90 interactivity 20.4-20.8 (vs 15.6-17.0). With (a)+(b)+(c) as well:
**38.0 ms**, P90 22.1-23.2.

**Frozen predictions v7** (proxy, no Ergo serving residual): C32 on v1cpsg as deployed = 285 tok/s/chip (s42/1;
4-seed 172, range 50-295); + (b)+(c) = 390 (4-seed 292); + reclaimed HBM = 608; FP8 KV what-if 673; capacity bound
1291. C1 whole-step region 43.2 ms TPOT (today), 38.0 ms with (a)+(b)+(c). Command: `cd ~/ergo-sim-runs/agentx &&
python3 tools/batch.py batch14.txt 26`.

## Decode attention recalibrated on j178 (v6, 2026-12-03) — supersedes the v4/v5 C32 numbers

Simulated, proxy (sim `trn2-ergo` @ 107258f3; runs `~/ergo-sim-runs/agentx/runs/v6b_*`, `v6c_*`; specs `batch12.txt`,
`batch13.txt`; tables `tables_batch12.md`). Changes:
- **Global decode attention = the j178 fold model**: per rank and global layer `0.03 + 0.93 ms x rows x keys / 1e6`,
  keys = the rank's CP stripe rounded up to 16k folds, **today for the longest row** (every row reads that many folds),
  rows = the CP set's padded rows (C32: 4 groups x 8; C1: 4 x 1, one real). Replaces the gqa_decode rows, which priced
  each request's own context (the v4 sim was 4-5x low for long resident rows, as attn found).
- **The engine's real KV pools and today's pair replication**: v1cp-c32 runs 1800 global + 128 local pages per rank
  (~2.3 GB/core, measured near the HBM edge) and replicates each KV head on its TP16 pair, so HBM holds **~0.92 M
  tokens of global KV** for the whole C32 replica (v4/v5 assumed ~5.1 GB/core free and the pair split: ~3.8 M).
- Decode buckets as the engine runs them (C32 8 rows per group, C1 1); prefill = v5 option 2 (16-layer prefill
  blocks, NKI option A at ~5x torch, sequence-parallel split, chunk 2048 per group).

| C32 variant (tok/s/chip) | s42 | s1 | s2 | s3 | mean | TTFT p50 s | TPOT p50 ms |
|---|---|---|---|---|---|---|---|
| today: pair-replicated KV, padded rows, longest-row folds | 139 | 78 | 105 | 160 | **121** | 37-609 | 118-152 |
| (a) TP-pair KV split (2x capacity, ~2x attention at >= 256k) | 304 | 432 | | | 368 | 283-432 | 131-132 |
| (b) skip padded rows | 246 | 131 | | | 188 | 257-590 | 75-80 |
| (c) per-row fold counts | 187 | 78 | | | 133 | 381-665 | 101-105 |
| **(a)+(b)+(c)** | 402 | 621 | 323 | 432 | **444** | 232-691 | 90-102 |
| (a)+(b)+(c) + pools grown to the HBM edge (+1.24 GB/core, ~+50 % pages) | 648 | 793 | 552 | 637 | **658** | 224-433 | 113-122 |

C32 warm-up (32 lanes cold) with the v5 option-2 prefill: 1003-1160 s in every variant (inside the 1800 s grace).
Reading: **C32 is HBM-KV-capacity bound first, decode-attention bound second.** (a) is the largest single lever
(x3: doubles capacity and halves long-context attention); (b) and (c) matter once (a) is in. Growing the pools
(cutting the ~0.9 GiB of unaccounted per-core HBM) adds +48 %. The v4/v5 C32 predictions (1068-1460) assumed ~2x the
pool and the split; they are superseded.

| C1 variant | TPOT p50 ms (s42 / s2) | P90 interactivity | decode step split (abc, ms) |
|---|---|---|---|
| today | 54.3 / 53.2 | 17.0 / 15.6 | global attention 4.7 of 52.1 |
| (a) pair split | 51.1 / 51.1 | 18.0 / 16.6 | |
| (b) skip padded rows (1 of 4 gathered rows) | 49.5 / 49.2 | 18.0 / 16.8 | |
| (c) per-row folds | 54.0 / 53.3 | 17.0 / 16.1 | (no effect with one real row) |
| **(a)+(b)+(c)** | **48.7 / 48.6** | **18.5 / 17.2** | launch/region skew 14.4, collectives 14.2, MoE 13.8, local+proj 4.8, global 1.1 |

C1: decode attention is a small part of the token after (a)+(b) (-10 % TPOT in all); the 16-layer-block region skew,
collectives and MoE are the remaining 88 % (the whole-step region from v4 is the next C1 lever: ~-10 ms).

**Frozen predictions v6** (proxy; no Ergo serving residual yet; GLM-engine composition factors; seed noise ~+-30 %
at these low C32 rates): C32 today-engine + v5 option-2 prefill = **121 tok/s/chip** (78-160); with (a)+(b)+(c) =
**444** (323-621); plus pools at the HBM edge = **658** (552-793). C1 TPOT p50: today **53-54 ms**, (a)+(b)+(c)
**48.6-48.7 ms**. Command: `cd ~/ergo-sim-runs/agentx && python3 tools/batch.py batch12.txt 28` (and batch13.txt).
Untrusted: the fold model's per-row approximation for (c) (mean stripe + half a fold per row), the torch / option-A
prefill MoE factor (v5 fit), and the 1.24 GB/core pool growth (assumes the unaccounted HBM can be reclaimed).

## Prefill (v5, 2026-12-03): reproducing j169's 520 tok/s, ranked options, C32 warm-up

Simulated (sim `trn2-ergo` @ adf1f4f8; `~/ergo-sim-runs/prefill`, C32 runs `~/ergo-sim-runs/agentx/runs/pf_c32_*`,
seed 42 only, ~15 % seed noise). **Reproduction:** one cold 315k-token prompt on the j169 C32 service config
(TP16 x CP4, prefill chunk 1024 per DP group, per-layer prefill regions, torch MoE) = **520 tok/s, TTFT 605 s**
(measured ~520 tok/s, 608-614 s) with two fitted constants: per prefill region 5.4 ms of launch / sync in series
with the device (from j143's per-region medians), and the torch MoE region = 24.4x the NKI option-A kernel row
(~21 ms per layer at 1024 rows; j143: 19.1 ms per region at 188 rows incl. overhead). The torch-MoE row-scaling and
the region constant are fits on one point, so this is **in sample**.
Attribution of the 1.97 s prefill step (1024 tokens): **torch MoE 1345 ms (68 %)**, region launches 362 ms (18 %,
67 regions), global attention under CP 146 ms (7 %), collectives 91 ms (5 %), projections + local attention 25 ms.

| rank | option | cold prefill tok/s (315k prompt) | cold TTFT s | prefill step ms | C32 warm-up s (32 lanes cold) | C32 tok/s/chip | C32 TTFT p50 s | C32 TPOT p50 ms | time to one C32 measurement | warm-up within 1800 s grace |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | best_rows: blk16 + NKI-A rows + split + chunk 2048 + CP fix | 12841 | 24 | 668 | 539 | 1459.9 | 97.07 | 116.8 | 29 min | yes |
| 2 | b16_A5x_split_c2k: blk16 + NKI-A 5x + split + chunk 2048 | 6031 | 52 | 1402 | 1135 | 1068.1 | 127.8 | 130.7 | 39 min | yes |
| 3 | b16_A5x_split: blk16 + NKI-A 5x + split | 4837 | 65 | 850 | 1413 | 1013.1 | 126.48 | 143.9 | 44 min | yes |
| 4 | b16_A5x: blk16 + NKI-A 5x | 1804 | 175 | 572 | 1804 | 436.2 | 246.43 | 305.6 | 51 min | NO |
| 5 | nkiArows: NKI option-A MoE at the kernel rows (j74 + owner sum + a2a) | 1513 | 208 | 681 | 1730 | 408.8 | 266.23 | 397.9 | 49 min | yes |
| 6 | split: one request's chunk split over the 4 DP groups (sequence-parallel prefill) | 1255 | 251 | 3266 | 5364 | 235.6 | 460.47 | 284.0 | 110 min | NO |
| 7 | c2048: chunk 2048/group | 914 | 345 | 2246 | 4499 | 154.5 | 39.46 | 1728.9 | 95 min | NO |
| 8 | c4096: chunk 4096/group | 1075 | 293 | 3816 | 3734 | 152.5 | 65.07 | 1984.8 | 83 min | NO |
| 9 | nkiA5x: NKI option-A MoE at the lead's ~5x over torch | 1148 | 274 | 896 | 2458 | 137.9 | 30.56 | 1050.9 | 61 min | NO |
| 10 | blk16: prefill regions of 16 layers | 623 | 506 | 1647 | 5444 | 89.6 | 60.3 | 1885.5 | 111 min | NO |
| 11 | cpfix: CP prefill overhead 1.45 -> 1.0 | 532 | 592 | 1925 | 5928 | 80.6 | 59.87 | 359.8 | 119 min | NO |
| 12 | base: as measured (j169): per-layer prefill regions, torch MoE, chunk 1024/group | 520 | 606 | 1971 | 6097 | 35.0 | 71.96 | 2363.9 | 122 min | NO |
| 13 | blk4: prefill regions of 4 layers | 599 | 526 | 1712 | 5574 | 34.1 | 70.71 | 1986.0 | 113 min | NO |

Time to one C32 measurement = ~300 s service start + warm-up + 900 s window + 30 s grace. The harness allows
1800 s of warm-up: only options 1-3 (and 5, barely) fit it.

**Ranking:** the torch MoE is the first blocker (option A at the kernel rows: 2.9x alone); then **split one
request's chunk over the 4 DP groups** (one cold prompt otherwise uses one of the four groups), then 16-layer prefill
regions, then chunk 2048. The combination at the measured option-A rate (NKI-A at ~5x + split + 16-layer blocks +
chunk 2048) gives ~6k tok/s cold, a ~19 min warm-up, and ~1070 tok/s/chip C32. With option A at its kernel rows
and the CP prefill fix: ~12.8k tok/s, 9 min, ~1460 tok/s/chip (the v4 decode-side prediction). Chunk size alone or
the CP fix alone buy little while the torch MoE dominates.

## Layout decision — v4 (2026-12-03): fused-region collectives, block size, real footprint

Same layouts as v3 (C32: TP16 KV-split x CP4, EP64; C1: same attention, EP8xETP8). New in the model (sim
`trn2-ergo` @ 3577730e, runs `v4_*`, `~/ergo-sim-runs/agentx/tables_batch8.md`):
- **Decode collectives inside the layer regions** (j111/j129/j133): per layer `a` + per collective-bearing region `b`
  (local B1 a 0.12 / b 0.25, B8 a ~0 / b 1.2; global B1 0.27 / 3.3, B8 0.31 / 1.1; MoE C32 0.28 / 1.5; MoE C1 ~0 /
  3.5 ms), replacing the per-collective rows for decode (prefill keeps the j85/j86 rows). Region = `block_layers`
  layers (one graph shared by identical blocks, j127).
- **Engine footprint with real weights** (v1-c32 17.60 GiB, v1-c1 17.71 GiB per core) + the measured 1.63 GiB reserve:
  modeled as the model's weights + an effective reserve of 1.56 GB (C32) / 1.68 GB (C1), i.e. 5.1 GB/core free.
- MoE j106: EP whole expert 145.5 us per active expert; C1 expert-TP item 37 us + ~45 us fixed per layer.

**Predictions by region block size L (simulated, proxy):**

| L (layers per region) | C32 tok/s/chip (seeds 42/1/2/3, mean) | C32 decode step ms (moe/attn_g/coll/host) | C1 decode step ms (moe/coll/host) | C1 P90 intvty (s42/s2) | compile per bucket (j127) |
|---|---|---|---|---|---|
| 4 | 1109/1268/1131/1027, **1134** | 97-107 (36-43/5-7/25.3/25.0) | **87.7** (13.8/9.0/57.0) | 10.7 / 10.8 | ~31 s |
| 16 | 1322/1468/1332/1236, **1339** | 79-88 (36-43/5-7/25.3/6.4) | **45.2** (13.9/9.0/14.4) | 19.8 / 19.4 | ~125 s |
| 64 (whole step) | 1394/1484/1416/1282, **1394** | 74-84 (36-43/5-7/25.3/1.7) | **34.6** (14.0/9.0/3.7) | 16.1 / 25.0 | ~691 s |
| C1 EP64, L 16 (reference) | | | 62.3 (22.7/25.3/6.4) | 14.6 / 15.0 | |

Reading: the per-region cost `b` (cross-rank launch skew of a collective-bearing region, 1.5 ms for the C32 MoE
region, 3.5 ms for C1's ETP region) dominates at small L: at L 4 it is 25 ms of a C32 step and 57 ms of a C1 token.
C32 loses only 4 % going from L 64 to L 16 (its step is MoE-weight bound), but C1 loses 23 % (45.2 vs 34.6 ms per
token). EP64 at C1 is now clearly worse than EP8xETP8 (62.3 vs 45.2 ms at L 16): the world-64 MoE collective per
layer (a 0.28 ms) is what ETP8 avoids. C32 decode collectives (25 ms = 16 x 0.31 global + 63 x 0.28 MoE + head) are
now the second-largest C32 step part after MoE (42 ms).

**Build order: 16-layer blocks first** (4 identical regions per step, ~125 s compile per bucket: workable dev loop;
C32 within 4 % of the whole step, C1 at 45 ms/token), then the **whole-step region (L 64)** for the C1 headline
(34.6 ms/token, -23 %) once the shapes are frozen (~11.5 min compile per bucket). Do not build L 4 (C1 2x slower).

### Frozen predictions v4 (supersede v3/v3.1)
```
Prediction: agentx_uc_c32_tput_per_chip, TP16 KV-split x CP4 / EP64 / measured footprint (17.60 GiB + 1.63 GiB):
  L 16 = 1339 tok/s/chip (mean of seeds 42/1/2/3; 1236-1468); L 64 = 1394 (1282-1484); L 4 = 1134.
Prediction: AgentX C1 decode step, TP16 KV-split x CP4 / EP8xETP8: L 16 = 45.2 ms (P90 interactivity 19.4-19.8),
  L 64 = 34.6 ms (P90 16.1-25.0, set by subagent prefill steps), L 4 = 87.7 ms.
Kind: proxy (no Ergo engine serving run; GLM composition factors and host constants; GLM-tokenizer token counts).
Simulator: ~/sim @ 3577730e (branch trn2-ergo). Runs ~/ergo-sim-runs/agentx/runs/v4_*/metrics.json;
  command: cd ~/ergo-sim-runs/agentx && python3 tools/batch.py batch8.txt 20 (batch8.txt = the exact specs).
Untrusted: fused-collective fits are from synthetic stacks at B 1 / 8 (C32 runs 16-32 rows per group), the region
  `b` of a mixed local/global/MoE region (modeled as the largest `b` of its kinds), uniform expert routing.
```

## Layout decision — v3 (2026-12-03): measured collectives, MoE, reserve; re-ranked

**Recommendation unchanged, and the margin grew.** C32: TP16 (KV head split by context) x CP4 on the **preferred rank
map (TP16 = 16 consecutive cores, CP4 = stride 16)**, EP64 all-gather dispatch + all-to-all combine. C1: same
attention map, **EP8 x expert-TP8** (ETP all-reduce on the chip-pair cells), 4-layer compiled blocks. TP8 x CP8 is
now clearly worse: the only TP8 x CP8 map that loads puts TP8 one core per chip (stride 4), whose all-reduces cost
65-75 us instead of 23-35 us.

Ingested (sim `trn2-ergo` @ 4e2bd12a, pushed): j85 collectives and rank maps (TP on consecutive cores vs one core per
chip; CP4 stride 16; CP8 chip pair; world all-to-all 37 us @ 64 KB ... 762 us @ 16 MB, used directly for the MoE
combine/dispatch), MoE j74 (prefill 174 us per 128-row item + 0.1 ms per call, route_owner_sum 2.0 ms per 2048 owned
tokens per core), j84 (expert-TP items 40 us at I_l 512, 56 at 1024, base ~75 us), attention j72 (decode_gather v4),
CP prefill overhead 1.45x (j51; a fix is planned, so this is pessimistic), engine reserve **1.63 GiB = 1.75 GB/core**
(j76). Not yet: host KV-tier bandwidth (j87 pending; v2's offline pricing stands: <= ~1 % at >= 10 GB/s per chip).
Tables: `~/ergo-sim-runs/agentx/tables_batch6.md` (runs `v3_*`).

**C32 (tok/s/chip, 4 trace seeds; simulated, proxy):**

| layout | reserve | s42 | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|---|
| **TP16 KV-split x CP4 (consecutive TP16, CP4 stride 16)** | **1.75 GB (measured v0)** | 1332 | 1499 | 1410 | 1265 | **1377** |
| same | 1.0 GB (target) | 1642 | 1624 | 1665 | 1425 | 1589 |
| TP8 (one core per chip) x CP8 (chip pairs) | 1.75 GB | 942 | 959 | 830 | 733 | 866 |

TP16 beats TP8xCP8 on every seed by 41-70 %. Getting the reserve from 1.75 to 1.0 GB/core is worth +15 %.
Recommended layout at the measured reserve: TTFT p50 32-140 s (p90 142-296), TPOT p50 112-122 ms (p90 162-210);
decode step 66-76 ms = MoE 37-45 (59 %), collectives 13.4, global attention 4.5-6.6, local attention + projections
6.7, host 3.8; prefill step ~920 ms (global attention 370-410, collectives 240, MoE 208).

**C1 (2 seeds; decode step is the stable number):**

| layout | decode step ms (moe/attn_g/attn_l+proj/coll/host) | TPOT p50 / p90 ms | P90 intvty (s42 / s2) |
|---|---|---|---|
| **TP16 x CP4, EP8xETP8, 4-layer blocks** | **42.2** (16.4/1.0/6.7/16.9/1.0) | 42.3 / 48-49 | **20.8 / 20.4** |
| TP16 x CP4, EP64, 4-layer blocks | 46.0 (23.6/1.0/6.7/13.4/1.0) | 46.1 / 52.3 | 19.2 / 19.1 |
| TP8 (stride 4) x CP8, EP64, per-layer regions | 52.2 (23.6/1.0/7.3/16.4/3.7) | 52.4 / 59 | 17.0 / 16.8 |

The measured expert-TP items (j84) are slower than v2 assumed, so EP8xETP8 now beats EP64 by only 8 % per token.
Collectives (16.9 ms) are the largest C1 component: put the ETP8 all-reduce on chip-pair cells, and fuse.

### v3.1 (same day): world-64 all-gather / reduce-scatter from the engine-path j86 table
Replacing the scaled 64-rank rows with j86 (sim @ 29e01da4; runs `v3b_*`, `~/ergo-sim-runs/agentx/tables_batch7.md`):
decode collectives rise to 16.1 ms (the world all-gather of a few rows costs ~39 us, not ~20), prefill collectives
fall (240 -> 183 ms). C32 means (4 seeds): **TP16 KV-split x CP4 at 1.75 GB: 1411** (1253-1520); at 1.0 GB: **1642**
(1470-1728); TP8 (stride 4) x CP8 at 1.75 GB: 874 (802-1027). C1 decode step: TP16 / EP8xETP8 / blocks **44.8 ms**
(P90 interactivity 19.3-19.8), TP16 / EP64 / blocks 48.6 ms (18.2), TP8 stride-4 / EP64 54.8 ms (16.2-16.3).
Ranking and recommendation unchanged. **These v3.1 numbers are the frozen predictions** (the block below, with
these values substituted; simulator 29e01da4, batch file `batch7.txt`, runs `v3b_*`).

### v3.2: host KV tier priced at the measured rates (j87/j91: HBM->host 24 GB/s node, host->HBM 98 GB/s node)
Recommended C32 layout (v3b runs; `~/ergo-sim-runs/agentx/tools/hosttier2.py`; traffic scaled to the 900 s window by
completed requests): offload **0.5-1.5 TB per window = 0.6-1.7 GB/s average** (link utilization 2.5-7 %), reload
1-2 % of 98 GB/s; per entry ~0.4 s offload (~11 GB) and ~0.1 s reload. Even fully serialized on a request's path that
is +0.15-0.65 s offload + ~0.1 s reload per request against TTFT p50 11-139 s, and the admission rate it allows (>1
request/s) is ~4x what C32 needs (0.2-0.35 requests/s). Headline impact: ~0 % overlapped, <= ~1 % serialized, at both
1.75 GB and 1.0 GB reserve. Needed: ~2 GB/s node-wide on average, ~6 GB/s to stay under 25 % with bursts (0.4 GB/s
per chip); measured 24 GB/s. Engine note: write prompt pages to the host tier as prefill produces them (write-through)
so an eviction frees HBM immediately instead of ~0.4 s later.

### Frozen predictions v3 (supersede v2)
```
Prediction: agentx_uc_c32_tput_per_chip, TP16 KV-split x CP4 (consecutive TP16, CP4 stride 16), EP64 all-gather +
  all-to-all combine, reserve 1.75 GB/core = 1377 tok/s/chip (mean of seeds 42/1/2/3; 1265-1499); at 1.0 GB/core
  1589 (1425-1665). TP8 (stride 4) x CP8 at 1.75 GB: 866 (733-959).
Prediction: AgentX C1 decode step, TP16 x CP4 / EP8xETP8 / 4-layer blocks = 42.2 ms (~24 tok/s/user median), P90
  interactivity 20.4-20.8; EP64 46.0 ms (P90 19.1-19.2); TP8 stride-4 / EP64 / layer regions 52.2 ms (P90 16.8-17.0).
Kind: proxy (no Ergo engine run; GLM composition factors decode 1.105 / prefill 1.53 and host constants; GLM-tokenizer
  token counts); no Ergo residual (GLM R18 head reproduced at -0.5 % on this checkout).
Simulator: ~/sim @ 4e2bd12a (branch trn2-ergo; profile.db rows from ergo_rows.py at that commit).
Deployment / evidence: ~/ergo-sim-runs/agentx/presets/v3_*.yaml, runs/v3_*/metrics.json; command: cd
  ~/ergo-sim-runs/agentx && python3 tools/batch.py batch6.txt 18 (batch6.txt = the exact specs).
Workload: AgentX uncapped corpus 23f152f6; C32 = 32 lanes x 48 entries, C1 = 1 lane x 8 entries; 900 s window after
  the harness warm-up.
Untrusted: host-tier DMA (j87 pending), 64-rank all_gather / reduce_scatter (scaled from 32-rank rows), uniform expert
  routing, GLM composition factors, CP prefill overhead (1.45x, being fixed).
```

### Ranked kernels / shapes (v3)
1. **Per-core HBM reserve** 1.75 -> <= 1.0 GB: +15 % C32 (each GB/core = ~1 M tokens of global KV).
2. **Routed MoE decode EP** (4 local experts, 1-8 rows/expert; ~59 % of the C32 decode step) and, for C1, the
   **expert-TP8 item (I_l 512, 1-2 rows) + its base cost** (16.4 ms of a 42 ms token).
3. **Decode collectives** (C1: 16.9 ms; C32: 13.4 ms): TP16 AG/RS on consecutive cores, CP4 stride-16 Q gather +
   partial exchange, ETP8 all-reduce on chip pairs, world all-to-all combine; fuse per layer.
4. **Global prefill attention under CP** (j51 1.45x KV-parallel overhead; ~43 % of a C32 prefill step) and the prefill
   world all-gather / all-to-all (26 %).
5. Global decode attention (decode_gather v4, now ~6-9 % of the C32 step), local attention + projections (6.7 ms).
6. Fewer compiled regions / host launch (C1).

## Layout decision — v2 update (2026-12-03): seeds, FP8-KV bound, host-tier reload

Model changes since v1 (sim `trn2-ergo` @ 954543a4, pushed): MoE combine = all-to-all of per-route bf16 rows to the
owning DP group (shared-expert partial still reduce-scatters); MoE decode rows = ~70 us base + 155 us per active
whole expert (busiest C32 core ~690 us/layer), router 15 us; global decode attention = decode_gather v4 (j72:
0.03 + 0.91 ms per M token-rows, was 1.39); FP8-KV what-if knob `global_kv_bytes`. Layouts unchanged from v1.
Results: `~/ergo-sim-runs/agentx/tables_batch5.md` (runs `v2_*`).

**C32, 4 trace seeds (tok/s/chip; simulated, proxy):**

| layout | seed 42 | 1 | 2 | 3 | mean | range |
|---|---|---|---|---|---|---|
| **TP16 KV-split x CP4, EP64, reserve 1 GB** (recommended) | 1810 | 1856 | 1820 | 1548 | **1759** | 1548-1856 |
| TP8 x CP8, EP64, reserve 1 GB | 1343 | 1464 | 1359 | 1255 | 1355 | 1255-1464 |
| TP16 ... with FP8 global KV (**what-if, not approved**) | 1984 | 1905 | 1904 | 1872 | 1916 | 1872-1984 |
| TP16 ..., prefill chunk 1024/group | 1736 | 1876 | | | 1806 | |

The ranking holds for every seed (TP16 KV-split beats TP8xCP8 by 23-35 % per seed; TP16's worst seed > TP8's best).
TP16 recommended: TTFT p50 8-103 s (p90 77-221), TPOT p50 116-121 ms, p90 161-185 ms; decode step 63-74 ms
(MoE 37-46 ms = 60 %, global attention 4.6-7.4, local attn + proj 6.7, collectives 10.5, host 3.8).

**(1) FP8 KV bound (global layers; halves KV bytes and the decode KV read):** C32 **+9 % mean** (+3 % to +21 % per
seed; 1759 -> 1916): the doubled KV capacity removes host-tier traffic almost entirely, but the step is then MoE- and
prefill-bound, so the gain is small. C1: decode step 33.1 -> 32.6 ms (-1.5 %), P90 interactivity 17.7 -> 18.4: no
material gain (global attention is ~1 ms of a C1 token). Recommendation to the operator: FP8 KV is not worth its
numerics risk for either point at today's kernel speeds.

**(2) Host-tier reload time** (not charged by the sim; priced offline from the sim's host-tier counters,
`~/ergo-sim-runs/agentx/tools/hosttier.py`): on the recommended C32 layout ~1450 host hits per run reload
~11 GB each (global KV striped over all 16 chips) and ~equal bytes are offloaded. At 10 / 25 GB/s host<->HBM DMA per
chip: **27-70 ms per hit** (vs TTFT p50 ~60 s) and **0.4-1.2 % link utilization**. So "not modeled" flatters C32 by
~1 % at most; it would matter only below ~1 GB/s per chip (0.7 s per hit, 12 % link use). Not measured yet:
the real host DMA rate (kv_pages gather/scatter kernels exist) - measure it once.

**(3) C1 (2 seeds):** recommended TP16 KV-split x CP4, EP8xETP8, 4-layer blocks: decode step **33.0 ms** (MoE 10.3,
collectives 13.9, local attn + proj 6.7, global 1.0, host 1.0); P90 interactivity 17.7 / 26.6 (TPOT p50 34.9 / 33.1).
EP64 / TP8 baseline with the new MoE rows: step 45.5 ms, P90 19.3 / 19.3. The P90 is set by subagent prefill steps
(~1.2 s each) landing between decode steps; collectives are now the largest C1 component (42 %).

### Frozen predictions v2
```
Prediction: agentx_uc_c32_tput_per_chip, TP16 KV-split x CP4 / EP64 all-gather + a2a combine / reserve 1 GB/core
  = 1759 tok/s/chip mean of 4 seeds (1548-1856); TP8 x CP8 = 1355 (1255-1464). FP8-KV bound: 1916.
Kind: proxy (no Ergo engine yet: GLM composition / host constants, GLM-tokenizer token counts); no Ergo residual
  (GLM R18 head reproduced at -0.5 % on this checkout).
Simulator: ~/sim @ 954543a4 (branch trn2-ergo; profile.db rows from ergo_rows.py at that commit).
Deployment: ~/ergo-sim-runs/agentx/presets/v2_c32_tp16_s{42,1,2,3}.yaml, v2_c32_tp8_s*.yaml, v2_c32_tp16_fp8kv_s*.yaml.
Workload: AgentX uncapped corpus (23f152f6), C32, 48 entries, 900 s window after harness warm-up, seeds 42/1/2/3.
Evidence: ~/ergo-sim-runs/agentx/runs/v2_*/metrics.json; command: cd ~/ergo-sim-runs/agentx &&
  python3 tools/batch.py batch5.txt 20  (batch5.txt = the exact specs).
Untrusted: 64-rank collectives and all-to-all (scaled / estimated), activation reserve 1 GB/core (assumed),
  host DMA (priced offline), uniform expert routing, GLM composition factors.

Prediction: AgentX C1, TP16 KV-split x CP4 / EP8xETP8 / 4-layer compiled blocks: decode step 33.0 ms (~30 tok/s/user
  median), P90 interactivity 17.7-26.6 (2 seeds); EP64/TP8 per-layer regions: 45.5 ms, P90 19.3.
Deployment: presets v2_c1_best*.yaml, v2_c1_base*.yaml (same simulator, workload C1 8 entries).
```

Next measured rows to ingest when they land: collectives at world 16/32/64 (bench added, beb2a86), MoE prefill
tiles and expert-TP items after the device reset, attention j51/j53; the engine bring-up timing (j66) is the first
chance to fit Ergo's own composition factors.

## Layout decision (v1, 2026-12-02 — ServingStudio DSE; supersedes v0)

Status: **simulated, not measured.** ServingStudioSim `~/sim` branch `trn2-ergo` (pushed to its origin), arch
`ergo_neuron_fp8`, kernel rows = fits of the ergo-trn2 device benches (attention j10/j15, MoE j14/j17) + estimates
(table below); engine composition / host constants carried from the GLM R18 fit (the checkout reproduces GLM's
measured R18 8k1k head: 453.8 vs 456.14 tok/s/chip, residual -0.5%, `~/ergo-sim-runs/glm-repro`). No Ergo serving
measurement exists, so there is **no residual for Ergo**: use the numbers to rank layouts and kernels; absolute
values carry the GLM-engine assumptions. The C32 metric is noisy (two trace seeds of one layout: 1706 vs 1961).
Workload: the GLM AgentX uncapped-corpus model (`~/ergo-sim-runs/agentx/tools`: harness warm-up, 32 lanes x 48
traces, subagents, think times, 900 s window; C1 = 1 lane x 8 traces), GLM-tokenizer token counts.

### Hard constraints (decide the layout family)
1. **One replica on all 16 chips.** FP8 experts = 1.01 TiB (16.93 GB per core at EP64-equivalent memory) + BF16 rest
   ~46 GB. Two replicas would need 2.3 TB > 1.65 TB HBM. 8 chips: impossible. So chips_used = 16, world = 64.
2. **Attention TP >= 8.** Per-core HBM 25.77 GB; with experts 16.93 GB, attention weights replicated per DP group
   (302 MB/layer x 64 = 19.3 GB at TP1) only fit at TP >= 8 (TP4: 24.5 GB total, no room for KV).
3. **Global KV must be spread over all 64 cores** (TP8 x CP8, or TP16+ with the KV head split by context, not
   replicated). At C32 / mean 219k the decode step reads ~459 GB of global KV (>= 19 ms/step at 370 GB/s/core even
   spread evenly); one 1M-token request = 64 GB of global KV = 8 GB per core of a TP8 group (does not fit) but 1 GB
   per core spread over 64.
4. **HBM KV capacity is the C32 limiter.** Free HBM per core after weights + 2.5 GB reserve (activations/runtime,
   *est*): see the table. At TP8 + all-gather MoE: 2.30 GB/core = **147 GB = 2.24 M tokens of global KV** for the
   whole replica (local window KV: 96 MiB per live sequence). C32 at mean 219k needs ~7 M tokens if every lane were
   resident -> only ~10 mean-length sequences (~16 median-length) can decode at once; the rest wait with their
   prefix in the **host tier** (2 TB DRAM: ~30 M tokens). The host tier and admission policy are therefore
   first-class; prefix recompute after eviction must never happen.

Per-core HBM (GB) by layout (experts 16.93 incl. per-channel scales; reserve 2.5 *est*):

| attn TP | MoE dispatch (shared/dense where) | attn | shared+dense | head (embed+lm) | total | free/core | global-KV tokens in HBM |
|---|---|---|---|---|---|---|---|
| 8 | all-gather (shared TP64) | 2.42 | 0.28 | 1.07 | 20.97 | 2.30 | 2.24 M |
| 8 | all-gather, embedding in host DRAM | 2.42 | 0.28 | 0.54 | 20.44 | 2.83 | 2.77 M |
| 8 | all-to-all (shared/dense TP8 in group) | 2.42 | 2.24 | 1.07 | 22.94 | 0.33 | 0.32 M |
| 16 (KV head split by context) | all-gather | 1.35 | 0.28 | 0.54 | 19.36 | 3.91 | 3.82 M |
| 16 (KV head replicated x2) | all-gather | 1.35 | 0.28 | 0.54 | 19.36 | 3.91 | 1.91 M |
| 32 (split) | all-gather | 0.81 | 0.28 | 0.27 | 18.56 | 4.71 | 4.60 M |
| 64 (split) | all-gather | 0.54 | 0.28 | 0.13 | 18.15 | 5.12 | 5.00 M |

(+ router 0.26 GB/core replicated in every row.) Consequences: (a) keep the shared expert and dense layer 0 sharded
over all 64 cores (an in-group TP8 copy costs 2 GB/core = 87 % of the KV room); (b) **a larger attention TP with the
KV head split by context (not replicated) buys 1.7-2.2x KV capacity**; (c) the embedding table can live in host DRAM
(+0.5 GB/core at TP8).

### Evidence (AgentX, simulated; full tables `~/ergo-sim-runs/agentx/tables_batch3.md`, `tables_batch4.md`)
All rows: 1 replica x 64 cores, MoE all-gather dispatch (router on own rows), shared expert / dense TP64, lm_head over
64, embedding in host DRAM, host prefix tier 23 GB/core, bounded-future KV admission, sequence-parallel prefill split.
Decode step = mean decode-only step; split = MoE / global attn / local attn + QKV-o proj / collectives / host.

C32 (tok/s/chip = harness-style total input+output per chip over 16 chips):

| layout | tok/s/chip | TTFT p50/p90 s | TPOT p50/p90 ms | decode step ms (moe/attn_g/attn_l+proj/coll/host) | prefill step ms |
|---|---|---|---|---|---|
| TP8xCP8, reserve 2.5 GB | 1020 (seed 1: 956) | 172/380 | 92/172 | 60.4 (34.4/6.6/7.3/8.2/3.8) | 1306 |
| TP8xCP8, reserve 1.0 | 1398 | 108/188 | 105/151 | 65.4 | 1303 |
| TP8xCP8, no host tier | 276 | 234/775 | 186/599 | 59.6 | 1437 |
| TP8xCP8, chunk per group without split | 409 | 553/650 | 89/245 | 60.2 | 1174 |
| TP8xCP8, expert TP2 | 906 | 213/406 | 87/142 | 59.1 (30.1/../11.3 coll) | 1473 |
| **TP16 (KV split) x CP4, reserve 2.5** | 1277 | 131/237 | 92/130 | 64.8 | 759 |
| **TP16 (KV split) x CP4, reserve 1.0** | **1706 (seed 1: 1961)** | 80/156 (56/113) | 108/141 | 68.7 (38.0/11.0/6.7/9.0/3.8) | 763 (attn_g 290, moe 175, coll 210) |
| same, chunk 1024/group | 1810 | 77/161 | 106/163 | 68.8 | 471 |
| TP32 (split) x CP2, reserve 1.0 | 1147 | 172/260 | 87/114 | 66.6 | 508 |
| TP64 (split), reserve 1.0 | 484 | 434/610 | 71/95 | 64.1 | 352 |

C32 bounds (TP16 KV split, reserve 1.0; *bounds*, not predictions): MoE x0.5 -> 2483 (+46 %; +35 % vs the two-seed
mean 1833); global attention x0.5 -> 2091 (+14 % / +23 %); collectives x0.5 -> 2022 (+10 %); at TP8: decode
proj/local x0.5 -> +0 %, composition factors 1.0 (no GLM excess) -> +6 %. HBM KV capacity moves it most: reserve 2.5
-> 1.0 GB/core = +34-37 %, TP8 -> TP16 KV split = +25 %, no host tier = -73 %.

C1 (P90 interactivity = 1000 / p90 TPOT; decode step is the stable number, p90 is from 20-30 requests and moves with
how many subagent prefills land in the window):

| layout | decode step ms (moe/attn_g/attn_l+proj/coll/host) | TPOT p50 / p90 ms | intvty p50 / p90 | TTFT p50 s |
|---|---|---|---|---|
| TP8xCP8, EP64 | 39.2 (18.5/1.2/7.3/8.2/3.8) | 39.5 / 45.6 | 25.3 / 21.9 | 1.67 |
| TP8xCP8, EP16xETP4 | 36.6 (12.6/1.2/7.3/11.4/3.8) | 43.4 / 56.7 | 23.1 / 17.6 | 1.77 |
| TP8xCP8, EP8xETP8 | 34.2 (10.1/1.2/7.3/11.7/3.8) | 40.6 / 63.6 | 24.6 / 15.7 | 1.89 |
| TP16 (split) x CP4, EP8xETP8 | 34.5 | 36.4 / 57.6 | 27.5 / 17.4 | 1.16 |
| **TP16 x CP4, EP8xETP8, 4-layer compiled blocks** | **31.7 (10.1/1.2/6.7/12.5/1.0)** | 31.8 / 53.6 | 31.5 / 18.7 | 1.16 |
| TP64, EP8xETP8, chunk 512 | 40.6 | 40.9 / 45.7 | 24.5 / 21.9 | 1.0 |

C1 bounds (EP8xETP8, TP8): collectives x0.5 -> step 28.4 ms (-17 %); MoE x0.5 -> 29.2 ms (-15 %); host ~0 -> 33.8;
4-layer blocks -> 31.4 (-8 %).

### Bottlenecks
- **C32 is HBM-KV-capacity bound**, not kernel bound: weights leave 2-4 GB/core; only ~2-4 M tokens of global KV fit
  vs ~7 M for 32 lanes at the mean context, so requests queue for admission (TTFT 56-170 s). Everything that frees
  HBM per core is worth more than any single kernel: activation/workspace reserve, KV split instead of replication,
  host-resident embedding. The host tier is mandatory (without it: -73 %).
- Within a step, decode is MoE-bound (55 % of the C32 decode step: busiest core with 4 active whole experts); prefill
  is global-attention (38 %), world AG/RS (28 %) and MoE (23 %).
- **C1 decode is latency-bound**: MoE 10-18 ms, collectives 8-12.5 ms (128-196 small collectives per token), local
  attention + projections 7 ms, host/launch 1-4 ms; global attention is only ~1.2 ms even at 200k+.

### Recommended layouts (v1)
- **C32**: 1 replica, 64 cores. Attention **TP16 with each KV head split by context over its 2 ranks** (no KV
  replication), **4 DP groups, global layers CP4 across them** (every sequence's global KV on all 64 cores); MoE
  **EP64 whole experts, all-gather dispatch**, router on own rows; shared expert + dense layer 0 TP64; lm_head vocab
  over 64; embedding in host DRAM; prefill chunk 1024-2048 tokens per group with one request's chunk split
  sequence-parallel over the groups; bounded-future (sglang-style) KV admission; host prefix tier (~23 GB/core of
  host DRAM); **target <= 1 GB/core of activation/workspace HBM**. TP8xCP8 is the fallback (-25 %).
- **C1**: same memory layout (TP16 KV split x CP4) with MoE **EP8 x expert-TP8** (I_l 512 shards, fp32 partial
  all-reduce over the 8) and the forward compiled in multi-layer blocks (4 layers per region); prefill chunk 512 per
  group. EP64 is within noise on P90 today because the ETP all-reduce adds ~3.5 ms; ETP wins once that collective
  and the per-item fixed cost shrink.
- Two replicas: refused by the memory model (38.4 GB/core of weights at world 32).

### Frozen predictions (simulated; for the engine to confirm or refute)
```
Prediction: agentx_uc_c32_tput_per_chip, recommended C32 layout (TP16 KV-split x CP4, EP64 all-gather, reserve 1 GB)
  = 1706 tok/s/chip (seed 42) / 1961 (seed 1); TP8xCP8 at reserve 2.5 GB = 1020 / 956. No Ergo head measured: no
  residual (GLM R18 head reproduced at -0.5% on the same checkout).
Kind: proxy (no Ergo engine; GLM-engine composition factors and host constants; GLM-tokenizer token counts).
Simulator: ~/sim, revision f8e89da3 (code + profile.db; docs at e25c30ae), branch trn2-ergo.
Deployment: ~/ergo-sim-runs/agentx/presets/c32_tp16_res1.yaml (c32_tp16_res1_seed1.yaml, c32_base.yaml).
Workload: AgentX uncapped corpus 23f152f6 (~/agentx-data/traces_uncapped.jsonl), C32, 48 entries, 900 s window,
  harness warm-up; traces ~/ergo-sim-runs/agentx/traces/<run>/.
Evidence: ~/ergo-sim-runs/agentx/runs/<run>/metrics.json; command: cd ~/ergo-sim-runs/agentx &&
  ~/sim/.venv/bin/python tools/scenario.py c32_tp16_res1 '{"conc":32,"entries":48,"embed_host":true,"split":true,
  "adm":"bf","tp":16,"cp":4,"dbuckets":[16,32],"reserve":1.0}'
Untrusted: 64-rank collectives (scaled), router, host-tier reload time (not modeled), activation reserve (assumed).

Prediction: AgentX C1 decode step (TPOT floor), TP16 KV-split x CP4, EP8xETP8, 4-layer blocks = 31.7 ms (31.5
  tok/s/user median); P90 interactivity 18.7 (TPOT p90 53.6 ms). EP64 / TP8 / layer regions: 39.2 ms, p90 21.9.
Simulator / kind / workload: as above, C1, 8 entries; preset ~/ergo-sim-runs/agentx/presets/c1_etp8_tp16_block.yaml.
```

### Kernel rows: measured vs estimated (what the predictions rest on)

| row | status | source |
|---|---|---|
| global decode attention (CP partial / fused block) | measured fit | j10/j15: 0.03 + 1.39 B ctx / 1e6 ms per rank-layer |
| local decode block, QKV/o-proj constants | measured fit | j10 |
| prefill attention (global long-prefix, local) | measured fit | j10 (k1 66.2 / k2 41.6 at tq 8) |
| prefill QKV / o-proj / KV write | measured fit | j10 |
| routed MoE, EP and expert-TP items (decode <= 32 rows, prefill 128-row tiles) | measured fit | j14/j17 + uniform-routing Monte Carlo for the busiest core |
| shared expert / dense BF16 shards at T <= 32 | measured | j17 |
| shared / dense at large T, lm_head, embedding, router | estimate | roofline at 145 TF/s GEMM, 650 GB/s DMA |
| all_gather / reduce_scatter 2-32 ranks | measured (GLM / flashnext runtime) | trn2-flashnext rows |
| world-64 and 16-rank collectives, all-to-all | estimate | scaled from 32 / 8 ranks |
| composition factors (decode 1.105, prefill 1.53), host per region 0.25 ms | GLM engine fit | GLM R18 |
| activation/workspace reserve per core (1.0-2.5 GB) | assumption | — |
| expert routing popularity | assumption (uniform) | real routing skew raises the busiest core |

### Ranked kernels / shapes to build and benchmark next (v1)
1. **HBM workspace per core** (activations, collectives buffers, prefill scratch for a 2048-row chunk x 4 groups):
   each GB/core freed = 64 GB = ~1 M tokens of global KV = the largest C32 lever (+34-37 % for 2.5 -> 1.0 GB).
   Measure the engine's real per-core reserve early.
2. **Routed MoE decode, EP whole experts** (4 local experts/core, 1-8 rows per active expert, 16-64 world rows):
   55 % of the C32 decode step; MoE 2x -> +35-46 % C32. For C1: **expert-TP8 items (I_l 512, 1-2 rows)** and its
   fp32 partial all-reduce (8 ranks, 8-16 routes x 32 KiB).
3. **Small collectives at decode** (C1: 12.5 of 31.7 ms): all-gather / reduce-scatter over TP16 (2 x 128 KiB rows),
   world-64 all-gather of 1-64 rows x 16 KiB and reduce-scatter of the gathered rows, CP4 Q all-gather / partial
   exchange, ETP8 all-reduce. Measure them at 64 ranks (only 32-rank rows exist); fuse per layer where possible.
4. **Global decode attention, CP partial** (tq 4-8 heads of one KV head, 16-64 rows, 16k-256k tokens per rank stripe):
   370 GB/s -> 650 GB/s ceiling; 2x -> +14-23 % C32.
5. **Prefill**: long-prefix CP attention (T 1024-2048 per group, prior 100k-1M striped over 8 ranks, tq 4) and the
   world AG/RS of 4-16k rows x 16 KiB per layer (28 % of a prefill step); MoE prefill tiles (158 us / 128 rows).
6. **Local attention + projections decode block** (tq 4 at TP16, 4-16 rows): ~6.7 ms per token at C1.
7. **Fewer compiled regions** (4-layer blocks: -2.8 ms per C1 token on the GLM host model).
8. Router (own rows), lm_head over 64 (4096 x 8192 per core), shared expert TP64 fixed cost (48 us).

Mapping to `LayoutConfig`: C32 = `attn_tp 16 (KV head split by context over 2 ranks), attn_cp 4 (global layers),
attn_dp 4, moe_ep 64, moe_tp 1, dense_tp 64, lm_tp 64`; C1 = same with `moe_ep 8, moe_tp 8`.

## Engine
- `ergo/neuron/engine`: layout config, step contract, layer loop with pluggable ops / collectives; see
  docs/INTERFACES.md "Engine / layout config". The CPU `RefOps` backend reproduces the reference token-exactly
  through the paged KV; the Neuron ops / runner are phase 2.

### Engine v1 data flow (scaffold, draft 2026-12-03; target presets `v1-c32` / `v1-c1`)
Ranks: 64, linear map. Rank r = 16 g + t: DP group g (0..3), TP position t (0..15); KV head h = t // 2, split index
u = t % 2 (the KV-split pair {2h, 2h+1} of a group shares head h). Groups: attn_tp = the group's 16 ranks
(consecutive), kv_split = the pair, global_cp = {t, 16 + t, 32 + t, 48 + t} (stride 16), world for MoE.

Per step, every DP group runs its own sequences (rows replicated over its 16 ranks); one region per layer for
attention and one for the FFN (C1: 4 layers per region):
- **Local layer (window 512)**: QKV for the rank's 4 Q heads + head h; the pair writes the same local K/V (local KV
  replicated in the pair: 96 MiB per live sequence per group, small); attention over the ring pages (attn agent's
  local decode / prefill kernels); o-proj partial; all-reduce over attn_tp (or reduce-scatter + all-gather).
- **Global layer (NoPE)**: every sequence's global pages are spread over the 8 ranks holding head h in the 4 groups
  x 2 split positions: logical page j of a sequence lives on owner o = j % 8, rank (16 (o // 2) + 2 h + o % 2), local
  slot j // 8. Decode: Q (and the new token's K/V) of all 4 groups all-gathered over global_cp (and the pair); the owner
  of the new token's page writes its K/V; each rank computes the partial attention (o, max, sum) of every gathered
  query over its own pages (attn agent's global decode v2 / CP partial kernel); partials returned to the query's group
  (all-to-all over global_cp, then the pair) and LSE-merged; o-proj partial + all-reduce over attn_tp. Prefill:
  `prefill_cp_flat_kernel` with the same page ownership (a chunk's new pages written by their owners). CP exchanges
  stay small (chip-pair / CP all-gathers above ~1 MiB abort: split or use all-to-all).
- **MoE (C32, EP64)**: router on the group's own rows (padded rows masked); dispatch = all-gather of the rows (bf16) +
  ids / weights over the 4 groups' matching ranks (each rank then holds every token of the step); decode: EP decode
  kernel -> fp32 partial -> reduce-scatter over world + all-gather over attn_tp (or all-reduce); prefill: option A
  (prefill kernel writes the all-to-all send buffer, all-to-all, owner-side sum with each group's tokens split over its
  16 ranks, all-gather over attn_tp). Shared expert / dense layer 0 TP64 partials ride the same reduction.
  C1: EP8 x ETP8 on the chip-stride (ETP) / chip-pair (EP) cells (`moe_cells`), ETP partial all-reduce on chip pairs.
- **KV manager changes**: the global pool becomes one pool shared by the 4 DP groups, striped by owner (8 stripes per
  KV head position; `alloc_g(stripe = j % 8)`), refcounts / prefix cache over it; local pools stay per DP group. Host
  tier: write-through of complete prompt pages while prefill produces them (sim note), so eviction frees HBM at once.
- **Reserve (<= 1 GB/core target, measured 1.63 GiB in v0)**: kernels instead of [rows, 4096] fp32 intermediates (the
  scratchpad is sized by the largest region), bf16 residual/output buffers at the row bucket, one bucket set per
  profile (fewer NEFFs), index tensors built once per step.
- Status: v0 ops (attn_dp 1) run and match on device; the v1 data flow above is not built yet (next: the striped
  global pool in the scheduler + CPU multi-rank emulation of the v1 regions with gloo, then device).

## Service
- `ergo/service`: OpenAI frontend, per-replica worker, continuous batching + chunked prefill, prefix cache over
  global-layer pages with retained sliding windows, host KV tier; CPU stub for tests; the real AgentX harness runs
  against it (docs/INTERFACES.md "Service / KV layout").

## Prefix cache and sliding layers (decided for the skeleton)
- Recomputing the window on a hit (prefill only the last <= 512 tokens) is **not** exact: those tokens' hidden states
  depend on their own windows, which reach further back. So a resumable boundary needs the sliding layers' K/V of the
  512 tokens before it.
- Chosen: local (sliding) layers use their own page pool; complete pages are immutable, so the prefix cache retains
  the 4 local pages before a cached boundary **by reference** (no copy; 4 x 48 layers x 32 KiB x 2 per KV head = 12
  MiB per boundary per KV head) and a resumed request starts its ring from them. One window per request (at the last
  page boundary of its prompt), LRU-evicted under local-pool pressure, spillable to the host tier.
