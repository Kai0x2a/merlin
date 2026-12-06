# DSPARK speculative decoding for C1 (dspark agent, 2026-12-04; scoping, CPU evidence, no device jobs)

Status: **scoped, CPU-measured acceptance, design and estimate; nothing built in the engine yet.** The operator lifted
"no dspark" on 2026-12-04 ("start investigating dspark too, starting from c1"). The AgentX tasks as written still
forbid speculative decoding (`CANDIDATE_CONTRACT.md`); enabling it there is the operator's call.

## 1. What DSPARK is

- **Method:** DSpark ("Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation",
  [arXiv 2607.05147](https://huggingface.co/papers/2607.05147)). It is a DFlash-style parallel drafter plus two heads:
  - **Parallel drafter:** a few transformer layers. Target hidden states from several layers are concatenated,
    projected and injected as K/V into every draft layer. The whole draft block runs in ONE forward pass.
  - **Markov head:** a low-rank (r = 256) bias from the previous token, sampled left to right. It is the sequential
    stage.
  - **Confidence head:** estimates the acceptance probability per position.

  The paper reports +60-85 % per-user speed over MTP-1 for DeepSeek-V4 serving.
- **Ergo's drafter:** [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) (public, rev dd6ea89,
  2026-12-01). Copy: `/scratch/models/ergo-dspark` (and `/scratch/models/ergo/dspark` inside the jobs' ergo-model mount, the default ERGO_DSPARK_DIR), sha256 OK.
  - Size: **3.24 B params, one 6.48 GB bf16 safetensors file**.
  - Layers: 5 Qwen3-style decoder layers, all `sliding_attention` (window 32768). Hidden 8192, GQA 64 q / 8 kv x 128
    (the target's attention shape), SwiGLU 16384, q/k norm, neox RoPE theta 1e6.
  - `fc` [8192, 5 x 8192] over the outputs of target layers **[1, 16, 31, 46, 61]**, then `hidden_norm`.
  - Markov head `markov_w1` / `markov_w2` [262144, 256]. Confidence head [1, 8448].
  - `block_size` 8, `mask_token_id` 4 (`<mask>`).
  - **No embedding or LM head of its own:** it uses Ergo's (`tok_embeddings`, `output.weight`).
- **Serving recipes:**
  - [vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo) and
    [vLLM day-0 blog](https://vllm.ai/blog/2026-12-01-amazon-ergo): `--speculative-config
    '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,...}' --draft-kv-pool`.
    Spec decode is on by default there. **c=1 on 8x B300: 101.4 -> 300.9 tok/s/user (2.97x)**, SPEED-Bench.
  - [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo): block 8 verifies 9 tokens. The
    Pareto choice at c=1 is block 7. The draft KV pool is ~24 % of the KV budget.
  - The sglang-neuron Trn3 reference (`decode/attn.py`, `step.py`) shapes its decode as a "DSPARK verify block" of
    S = 7 tokens with *simulated* acceptance. It has no drafter.
- **Inference semantics** (vLLM `qwen3_dflash.py`, `qwen3_dspark.py`, `v1/worker/gpu/spec_decode/{dflash,dspark}`,
  `eagle3_utils.py`):
  - **Layer ids:** `target_layer_ids` are captured "after layer i" (aux index i + 1). So they are the residual
    stream after 0-based layers 1, 16, 31, 46, 61.
  - **Context:** every verified position's 5 features go through `fc`, then `hidden_norm`, then per draft layer
    `k_norm(k_proj)` + RoPE and `v_proj`, into the draft KV.
  - **Query block (anchor-first):** N positions `[anchor, <mask> x (N-1)]` at p .. p+N-1. Position i predicts
    token p+i+1, so N query rows give N drafts.
  - **Attention:** the block sees context positions < p and itself.
  - **Causality:** vLLM resolves all-`sliding_attention` layers without `is_causal` as **causal** within the block.
  - **Sampling:** greedy argmax of (base logits + `w2 @ w1[prev]`), prev = anchor, then each draft.
  - CPU reference of all this: `ergo/dspark/draft_ref.py`.

## 2. Acceptance measured on Ergo's own greedy outputs (CPU, exact; `tools/dspark_accept.py`)

**Method:**
- **Target features:** the CPU reference (fp32, MXFP4 experts) runs teacher-forced over prompt + greedy output of
  each record and saves the outputs of layers 1/16/31/46/61. The head argmax equals `output_ids` at 690/690 (oracle
  set).
- **Drafts:** the drafter runs at every output position as the anchor.
- **Simulation:** greedy spec decode on the record's greedy path. A step at anchor i accepts the leading drafts equal
  to output_ids[i+1 ..] and emits k + 1 tokens.
- **tau** = mean tokens per verify step (bonus included).

**Oracle set** (`ergo/reference/golden/oracle`: france, code_fib, reason_train, agent_tool, agent_followup; 690 output
tokens; short prompts):

| variant | N=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | per-position acceptance |
|---|---|---|---|---|---|---|---|---|---|
| **causal block + Markov (vLLM semantics)** | **1.91** | **2.74** | **3.51** | **4.13** | 4.60 | 4.93 | 5.48 | **5.76** | 0.88-0.92, flat |
| bidirectional block (N = 8 run) | 1.74 | 2.31 | 2.76 | 3.13 | 3.33 | 3.72 | 3.85 | 3.94 | 0.70-0.82 |
| bidirectional, N = 4 block | 1.87 | 2.60 | 3.31 | 3.85 | | | | | 0.88-0.90 |
| causal, no Markov head | 1.76 | 2.20 | 2.51 | 2.71 | 2.75 | 2.84 | 2.87 | 2.90 | 0.67-0.80 |

- **Per record (causal, N = 3):** agent_tool 3.52, code_fib 3.49, reason_train 3.71, agent_followup 3.25,
  france 3.00.
- **The checkpoint is trained causal:** the causal block is clearly best, as vLLM resolves it. With a causal block,
  the first N drafts of an 8-block equal those of an N-block, so truncating to N <= 8 is exact and free.
- **The Markov head roughly doubles the gain at N = 8.**
- **Confidence head is calibrated:** predicted 0.63 / 0.87 -> observed 0.69 / 0.86. Usable later for adaptive N.

**Agentic set** (6 prompts from `tools/dspark_prompts.py`: 4 coding-agent turns with tool results in context, 2 chat;
Ergo's own greedy outputs, 1163 tokens; CPU generation, then the same pipeline). Results:
`~/ergo-work/dspark/accept_agentic.json`.

| variant | N=1 | 2 | 3 | 4 | 8 | per-position acceptance |
|---|---|---|---|---|---|---|
| **causal (vLLM semantics)** | **1.81** | **2.50** | **2.90** | **3.30** | **4.09** | 0.84-0.88 |
| prompt context cut to its last 64 tokens (a prefix-cache hit) | 1.79 | 2.40 | 2.85 | 3.15 | 3.78 | 0.81-0.87 |

- **Per record (N = 3):** ag_cors_setting 3.36, ag_explore 3.50, ag_write_test 3.39, ag_fix_dates 2.97, chat_sql
  3.00, chat_design 2.28 (free-form reasoning prose, the lowest).
- **Agentic text accepts less than the oracle set** (2.90 vs 3.51 at N = 3): long reasoning prose. The estimate
  below uses both.
- **A missing draft context for the cached prefix costs little:** -2 % at N = 3, -8 % at N = 8. The drafter leans on
  recent context.
- **Real routing overlap** (the CPU reference's router on these outputs, consecutive decode tokens): the busiest EP64
  rank's items are 1.31 / 1.71 / 1.97 / 2.12 / 2.56 for S = 1 / 2 / 3 / 4 / 8. Uniform routing gives 1.30 / 1.83 /
  2.13 / 2.33 / 3.07, so consecutive tokens share experts and verify-step MoE growth is smaller than uniform.

## 3. C1 design: SP-verify (the verify block spread over the DP groups, one row per group)

Layout v1cp-c32 has 4 DP groups (TP16 each). A verify step for the single C1 request feeds
**S = 1 + N <= 4 tokens [anchor, d1, .., dN], token t as row 0 of DP group t.**

**Why this avoids the multi-row block bug:**
- The parked bug corrupts hidden rows > 0 of a group inside multi-layer regions
  (`docs/perf/multirow-block-decode.md`).
- j304 localizes it to the read of `x` after an in-region collective (`h = rms(x.index_select(0, rows))`), not to
  the attention launch.
- Row 0 is exact in every j261-j309 cell. SP-verify never has a real row > 0, so it runs in today's block-16 regions
  at today's row bucket (8).
- **Not a fix, and not usable for S > 4:** S tokens as rows of ONE group, or as Tq query rows of one prefill-style
  launch, still put S rows into that group's `x`. By j304's localization that would hit the bug. A Tq-variant xprobe
  is listed as a device item, but this design does not depend on it.

**What a verify step is** (the same graphs as a C1 decode step except where noted):

- **Embed / head:** 1 row per group, as today. The head returns the argmax of every piece:
  g0 .. g(S-1) = the target's next tokens after anchor, d1, ...
- **Local layers (48):** each group computes its row's QKV.
  - **New:** the S new K/V rows are all-gathered over `attn_dp` and every group writes all of them into its own copy
    of the request's local ring before attention reads it. This is exactly what SP prefill already does
    (`attn_body`'s `slots_w.shape[0] != k.shape[0]` branch, `NeuronOps._sp_slots`), here at Tq = 1.
  - So row t sees positions p .. p+t-1 written in this step.
  - The scheduler keeps a ring per group for the request during decode (today's SP helper rings live only through
    prefill).
  - **Ring sync at spec start:** a helper group needs the request's last 511 positions in its ring.
    - It already has them after a cold prompt fully SP-prefilled from position 0, if the helper rings are kept.
    - It does not after a prefix-hit prefill or an owner-finished tail, the usual AgentX multi-turn case.
    - So spec decode starts with a one-time **ring sync** of the owner's <= 5 ring pages x 48 local layers to the
      3 helpers: an `attn_dp` all-gather region, ~31 MB per rank, a few ms per request.
    - The host-tier spill / fill ops cannot do it: the host store is per rank process.
- **Global layers (16), CP4:** the decode CP path already all-gathers the 4 groups' q / k / v and has each page owner
  write the new K/V. The partials use per-row positions. Here the 4 rows are one request at positions p .. p+3,
  causal by position.
- **MoE (63):** the EP decode kernel on the 32 gathered rows (4 real instead of 1). No code change.
- **Rejected drafts need no rollback:** their K/V sit at positions > the accepted length. No query reads a position
  > its own, and the next step rewrites positions p+k+1 .. p+k+S before reading them. The prefix cache only ever
  holds full pages of accepted tokens.
- **Accept (greedy, exact):** k = the number of leading i with d(i+1) == g(i). Emit g0 .. gk (k + 1 tokens,
  truncated at EOS / max_tokens). The next anchor is gk at p + k + 1.
- **Drafter** (after the head; first host-driven, later on device in the last region):
  - **Context write:** the 5 aux rows of every verified position. For simplicity, all S positions are written:
    stale ones are masked by position and overwritten next step. Rows go through `fc` + `hidden_norm` + 5 x (k_norm
    K + RoPE, V) into a per-request draft KV ring of 32768 positions.
  - **Query block:** [gk, `<mask>` x (N-1)] at p+k+1 .., 5 layers, final norm.
  - **Logits:** the target LM-head shard per rank (vocab-sharded, already resident).
  - **Markov loop:** N sequential steps of local (max, idx) + a world all-gather of the pairs.
  - **Sharding:** TP16 per DP group, the attention's head map: rank t holds q heads 4t..4t+3 and kv head t // 2.
    About 1 ms of weight streaming + 10 attn_tp all-reduces + N world all-gathers.
  - **HBM per core:** 0.41 GB weights + 0.13 GB `markov_w1` (replicated) + 0.08 GB draft KV ring (32k window, 1 kv
    head x 5 layers) = **~0.62 GB of the ~2.3 GiB C1 headroom**. TP64 would be ~0.32 GB at the price of world
    all-reduces.
- **Prefill:** the aux features of the prompt's last 32768 positions fill the draft ring. Under SP prefill, each
  piece's rows are all-gathered over `attn_dp`. This costs about 0.1 ms per 4k-token step against ~1.1 s.

**Correctness:**
- Every emitted token is a target argmax on the greedy path, so greedy spec decode equals plain greedy decode exactly
  in exact arithmetic. The CPU proof (step 3) checks tokens identical to non-speculative greedy through the
  engine + scheduler: CPU emulation, forced acceptance patterns, EOS inside a block, max_tokens, page / ring
  boundaries.
- On device, each verify row runs the kernels of a plain decode row 0 at the same row bucket. Matmuls and the MoE /
  head reductions are per row. The local ring holds the same K/V values, written one step earlier or later.
- Device tokens should therefore match plain device decode up to near-ties. The task's tiered teacher-forced gates
  apply unchanged: run the fr gate with dspark on.

## 4. Cost per step and the C1 estimate

**Base step.**
- **j322** (engine2, decode_bench C1 B1 8k, block 16): MoE at 1 row per group + attention launches at 8 rows +
  `local_attn=fused` + GATE_PRE = **46.55 ms** (p90 47.5). The service p50 is 47.0 / p90 49.0, and the fr gate
  passed.
  - Without fused: 50.9 ms. The old rows-8 profile: 60.3 ms.
- A verify step uses the same buckets: plan_rows gives R = 1 per group, so MoE T = 4. Attention launches use
  attn_rows().
- **Verify-specific:** the verify launch runs the torch local path, because the fused kernel has no gathered-K/V
  write. That costs about +3.5 ms (torch vs fused) until attn adds that variant.

**Verify-step increments:**
- **MoE: the busiest rank's routed-expert items**, real routing (section 2): +0.41 / +0.66 / +0.81 items at
  S = 2 / 3 / 4. At 147 us per item x 63 layers (j300 / j302) that is **+3.8 / +6.1 / +7.5 ms**.
  - Uniform routing would give +4.8 / +7.7 / +9.5 ms.
  - The fixed kernel cost, router, gather and world all-reduce are unchanged (same T).
- **Local K/V all-gather:** 48 x ~20 us = +1.0 ms.
- **CP rows:** Br = pow2(S) real query rows. +0.1 ms at 8k, up to ~+1.8 ms at 300k by the j178 fold model; 0.5 ms
  is used below.
- **Drafter:** ~1.5 ms, including a region floor.

| S (N drafts) | step ms (base 60 / 50) | tau agentic / oracle | tok/s/user at base 60 | tok/s/user at base 50 |
|---|---|---|---|---|
| 1 (plain) | 60 / 50 | 1 / 1 | 16.7 | 20.0 |
| 2 (1) | 66.8 / 56.8 | 1.81 / 1.91 | 27-29 | 32-34 |
| 3 (2) | 69.1 / 59.1 | 2.50 / 2.74 | 36-40 | 42-46 |
| **4 (3)** | **70.5 / 60.5** | **2.90 / 3.51** | **41-50** | **48-58** |
| 8 (7), needs the multi-row bug fixed (2 rows per group) | ~77 / ~67 | 3.95 / 5.48 | 51-71 | 59-82 |

**At j322's measured base (46.55 ms):**
- **Today:** 21.5 tok/s.
- **S = 4:** 46.55 + 3.5 (torch local) + 7.5 (MoE) + 1.0 (local all-gather) + 0.5 (CP) + 1.5 (drafter) = **60.5
  ms**, giving **48 tok/s (agentic tau 2.90) to 58 tok/s (oracle tau 3.51): 2.2-2.7x**.
- **With a fused gathered-write variant** (attn): ~57 ms, 51-62 tok/s.
- **S = 3:** ~59 ms, 42-46 tok/s.

**C1 now pipelines plain decode** (1839705, j326: ERGO_PIPELINE=1, B1 decode p50 40.0 ms = 25 tok/s):
- dspark steps run serial (no look-ahead), so the comparison is ~60.5 ms per verify step (48-58 tok/s) vs 40 ms
  plain = **1.9-2.3x**.
- Pipelining verify steps is the next design item (written up in docs/INTERFACES.md, "Pipelined DSPARK
  verify"). The next block's anchor and drafts are only known after the
  host accept, so it needs device-side accept + drafts feeding the next launch (as the [FEED] path does for one
  token). It would recover most of the ~7-9 ms per step that pipelining saves.

**Notes:**
- **P90 interactivity** (1000 / p90 TPOT over requests): the low-acceptance requests set it. chat_design's 2.28 at
  N = 3 gives ~38 tok/s at base 50.
  - Expect ~2.4-2.9x on mean per-user speed, and somewhat less on P90.
  - The operator's 55-60 tok/s guess is the oracle-like end at base 50.
- **Levers on the verify step:**
  - **MoE item cost:** fp8 128-136 us instead of 147 trims ~0.6 ms at S = 4.
  - **EP8 x ETP8 for C1** (moe, j310): the busiest-rank load grows more slowly with S.
  - **The drafter folded into the last region.**
- **Simulator:** not used. tau is the dominant uncertainty, and the step model is additive on measured pieces.

## 5. Code changes and owners

**Scheduler / service (scaffold):**
- **Profile option** `dspark_n` (0 = off, <= dp - 1), C1 only. Spec decode runs only while a single request decodes;
  otherwise plain decode.
- **Rings and pages:** the request keeps one local ring per DP group through decode. This generalizes `sp_rings`:
  page reservations per group, lazy allocation up to pos + N in the global stripes and every ring.
- **Verify step:** `SeqRows` pieces (group t: token t at pos + t, n = 1, sample).
- **Accept rule:** EOS / max_tokens inside a block; pos += k + 1; the drafts come back from the runner.
- **Runner contract:** per-piece tokens + `drafts {rid: [..]}` (ModelRunner + CPU stub).

**Engine / attention (engine2, attn):**
- **`begin()`:** SP-verify decode launches with dp x B local write slots (like `_sp_slots`).
- **Ring-sync region:** owner -> helper local pages over `attn_dp`, as a new KV op from the scheduler.
- **`attn_body`:** the SP write at Tq = 1 (torch path today). The fused / NKI local decode kernel needs the gathered
  write variant (attn).
- **CP decode:** a check that 4 rows of one rid in one step see each other's new keys.
- **`head_all`:** per piece.
- **Aux capture** at layers 1 / 16 / 31 / 46 / 61.
- **Drafter:** module, weights, draft ring and region (dspark writes it, engine2 integrates). Runtime switch
  `dspark=N` with the drafter weights-resident.
- **Prefill:** fill the draft ring.

**MoE (moe):**
- **Nothing is needed for correctness.**
- **Requested:** a synthetic bench of the decode layer at 4 real / 32 gathered rows vs 1 real (the +9.5 ms
  prediction), and the ETP variant at the same rows.

**dspark (this agent):**
- `ergo/dspark/draft_ref.py` (done), the engine drafter module, the accept logic and the CPU proofs.

## 6. Open risks

- **tau on AgentX:**
  - **Long contexts and diverse reasoning text:** the agentic set (section 2) is the closer proxy.
  - **Prefix-cache hits:** a cached prefix has no draft context. The draft ring then starts at the new turn's
    tokens: unmeasured. Mitigation: keep the C1 session's draft ring across turns, or add draft-KV pages to the
    global pool. vLLM's `--draft-kv-pool` is the latter.
- **Real routing is not uniform:** consecutive tokens may share experts, which lowers MoE growth. The CPU routes
  capture measures it.
- **Device:** new graph variants (SP-verify local write, drafter region): compile time and HBM.
- **S is capped at 4 by DP4 until the multi-row bug is fixed.** S = 8 would add ~+40 %.

## 7. Interface for step 3 (proposed by dspark 2026-12-04; to agree with engine2 and scaffold)

Everything is gated: with `dspark_n = 0` (default) and no `StepBatch.spec`, every touched function behaves as
today, and no graph or cache key changes. dspark owns `ergo/dspark/*`: the drafter, the scheduler subclass, the
accept rule and the CPU tests. The touch points below are in other owners' files. dspark makes them on dev/dspark
and the owner reviews the diff, unless the owner prefers to make them.

### Contract (`ergo/neuron/engine/batch.py`, shared)

- **`StepBatch.spec: dict = {}`** maps rid -> `{"n": N, "drafts": [d1..dN] | None}` for the requests this step
  speculates on (plain Python, picklable; `DeltaCodec` carries it). The rid's rows in the step are either:
  - **a verify block:** N + 1 one-token pieces, piece t = `[anchor, d1..dN][t]` at position p + t, in DP group t,
    all with `sample=True`; or
  - **prefill rows / SP pieces** (`drafts=None`): the engine fills the draft context, and when the prompt ends it
    also proposes the first drafts.
- **Return value:** `ModelRunner.step` returns `{rid: SpecOut(tokens, drafts)}` for a spec rid instead of an int.
  `tokens` = the target argmax of every piece in group order (`[g0]` at a prefill end). `drafts` = the next N
  drafts, proposed from anchor g_k at p + k + 1, where k = `accept_len(drafts_in, tokens)` (`ergo/dspark/accept.py`,
  pure Python, shared by the engine and the scheduler).
  - `SpecOut` is a 2-tuple, picklable, defined in batch.py.
  - The worker passes the dict through unchanged, and only the dspark scheduler reads it.

### Engine (engine2: `model.py`, `neuron_ops.py`, `runner.py`, `warmup.py`)

1. **`NeuronOps.begin`:** when `step.batch.spec` holds a verify block, the decode launch gets SP local write slots
   for every group's piece. This is the `_sp_slots` logic at Tq = 1: dp x B slots in this group's ring, so
   `attn_body` takes its existing gathered-K/V branch.
   - Such a launch runs the torch local path; `local_attn=fused` has no gathered-write variant yet (attn).
   - Static per launch, so it belongs in the graph key.
2. **Aux capture:**
   - `block_body(..., caps=(i, ...))`, a static tuple of in-block layer indices, also returns
     `torch.stack([x after layer i])` [len(caps), R, H].
   - `NeuronOps.block` passes `caps` = the block's layers in `ops.dspark.cap_layers` (1 / 16 / 31 / 46 / 61) when
     the step has `spec`, and stores the result in `ops.caps[layer]`.
   - Per-layer path (`_layer`): the same store after layer i.
   - Only spec steps change graphs; plain steps keep their keys.
3. **`head_all`:** additionally fills `self.pieces = {(rid, group): token}`. The return value is unchanged.
4. **`ErgoEngine.forward`:** after `head_all`, if `batch.spec` and `ops.dspark`, return
   `ops.dspark.after_step(self, batch, step, toks)`. The dspark module computes accept, writes the draft context
   from `ops.caps`, runs the drafter regions and builds the SpecOut dict. 3 lines.
5. **`NeuronOps.run_ops`:** a new KV op `("lsync", src_group, {dst_group: [(src_page, dst_page), ..]})` in every
   group's list. It dispatches to `ergo.dspark.ring.ring_sync(ops, op)`: one `attn_dp` all-gather of the owner
   group's local pages (all local layers), and helper groups write them into their pages. 2 lines.
6. **`runner.build_rank_engine`:** when `prof.dspark_n` (or engine option `dspark=N` at start-up),
   `ergo.dspark.drafter.attach(ops, layout, rank, path)` loads the drafter shard (TP16 over attn_tp, the attention
   head map) and the draft ring. Weights-resident; `set_option("dspark", 0)` disables it at runtime. 2 lines.
7. **Warm-up plan:** when the drafter is attached, add the spec cases: an SP-verify decode step at the profile's row
   bucket, the drafter regions at N and the ring sync. These are listed by `ergo.dspark.drafter.warm_cases(ops)`.

### Service (scaffold: `settings.py`, `worker.py`, `stub.py`)

1. **`Profile.dspark_n: int = 0`** (C1 later: 3 = N drafts, S = N + 1 <= attn_dp). Also in `SCHED_KNOBS` for
   runtime A/B.
2. **`worker`:** `Scheduler(...)` -> `make_scheduler(prof, ...)`, which returns `ergo.dspark.sched.DSparkScheduler`
   when `prof.dspark_n > 0` (2 call sites).
3. **The frontend must accept several `(rid, tok, fin)` triples for one rid in one `tok` message, in order** (a
   verify step emits 1..N+1 tokens). To check: it already iterates the list.
4. **The stub runner** gets an optional spec mode (deterministic drafts with injected errors) for service-level
   tests. dspark writes it.

### DSparkScheduler (dspark, subclass of `Scheduler`)

- **When it speculates:** only when exactly one request is decoding and none is prefilling. Otherwise it runs plain
  decode / prefill steps, unchanged.
- **Rings:** the request keeps its SP helper rings past prefill (it does not call `_sp_end` at prompt end). When it
  starts speculating without valid helper rings (prefix hit, owner-finished tail), it emits `lsync` first.
- **Verify pieces:** built like `_sp_pieces`. Pages are allocated up to p + N in the global stripes and every ring.
  N is capped by the remaining max_tokens / max_context.
- **Accept:** emitted tokens = `tokens[:k+1]`, cut at the first EOS / length.
- **Drafts:** the request stores the returned drafts for the next step. A plain step in between (another request
  arrives) drops them, and the next spec step starts from a fresh draft: after a plain decode step, the engine
  proposes again (`spec` with `drafts=None` on a 1-row decode piece).

### CPU proof (dspark, `ergo/dspark/tests/`)

- **Emulation:** the multi-rank CPU emulation of `test_neuron_ops_dp_cpu.py` (gloo; tp 2 x dp 4, CP, tiny
  synthetic model, block 1 and 4) with a tiny synthetic drafter.
- **Claim:** tokens identical to plain greedy, for:
  - forced acceptance patterns (all accepted / none / mixed; an oracle drafter with injected errors);
  - the real drafter path;
  - EOS inside a block, max_tokens, page and ring wraps;
  - prefix hit + lsync.
- **Drafter parity:** the sharded drafter equals `draft_ref.py` (synthetic weights, tp 2).

## 8. Step 3 status (2026-12-04): built, CPU-proven, device items pending

**Interface:** built as section 7. engine2 and scaffold agreed the touch points; their diff review is pending before
main.

**After merging main's step pipelining** (b340782 / 4c01ab9 / 22433fe; reviews by scaffold and engine2):
- `StepBatch.spec` is a regular dataclass field (`dict`, default empty). The codec's generic extra-field path
  carries it.
- Spec steps run synchronously: `_forward` calls `head_all` with sync on a spec batch.
- `DSparkScheduler.schedule_ahead` returns None, so ERGO_PIPELINE=1 runs serial while dspark is on. Verify steps
  follow the base `inflight` release rule.
- On C1's `local_attn=fused` (wqkv stored transposed), verify launches run `"fused_t"`: the torch path on the
  transposed weights, in the block and per-layer paths. The nkilib kernel has no gathered-K/V write yet (attn: a
  variant would save ~3.5 ms per verify step).
- `dspark_n` is start-up only (it selects the scheduler class), so it is not in SCHED_KNOBS.
- **`local_attn=nki`** (the NKI core kernel) stays "nki" under a verify block. It reads the pool after the gathered
  write, which should be right but is untested with dspark. No profile uses it today.

**Differences from the section 7 text:**
- `make_scheduler` lives in `scheduler.py`; the worker imports it.
- The stub's spec mode is `ergo/dspark/stub.SpecStubRunner`, chosen by the worker for runner "stub" with
  `dspark_n > 0`.
- The frontend needed no change: its "tok" handler already takes several triples per rid.
- One extra gated knob in `cp_attn.decode_index(spec=True)`: Br = pow2(#pieces) for a verify block instead of the
  padded Bt.
- The drafter is attached by `runner.build_rank_engine` when `prof.dspark_n > 0`; no separate engine option.
  `dspark_n` is start-up only.
- Buckets follow engine2's split: R from `plan_rows` / DECODE_ROWS (1 real row per group at C1); the decode launch
  and the verify write slots at `attn_rows()`; pad rows write the scratch slot.

**CPU proofs** (all in the dev image, on CPU):
- **`ergo/dspark/tests/test_dspark_cpu.py`** (gloo, tp 2 x dp 4, CP, SP prefill, block 1 and 4; tiny synthetic
  target + tiny synthetic drafter). The script: a cold prompt, a second request arriving mid-spec, then a prefix
  hit. Every mode gives **tokens identical to plain greedy**:
  - "real": the drafter's own drafts (random weights, all rejected: 40 verify steps, 3 ring syncs), after running
    the warm-up cases and `reset_kv`.
  - "oracle": the plain continuation with injected errors. Decode steps fall from 61 to 37, with 24 drafts
    accepted.
  - The engine drafter's proposals equal `draft_ref` on the reference model's features (37 / 37).
  - **On `local_attn=fused`** (head_dim 128 config, a lone request so every decode step is a verify step): tokens
    equal plain greedy on the torch path, 9 verify steps with 27 drafts accepted. The nkilib kernel never ran (all
    verify launches took `fused_t`).
- **`test_dspark_sched.py`** (DSparkScheduler on the CP spec stub):
  - outputs equal the stub model's greedy;
  - arrival mid-spec and prefix hit;
  - EOS inside an accepted run is cut;
  - max_tokens 1 / 2 / 5 / 23;
  - cancel mid-streak;
  - pages, reservations and helper rings back to zero, `kv.check()`;
  - a plain StepBatch pickles exactly as before.
- **`test_dspark_service.py`** (the real service on the spec stub, profile STUB + `dspark_n=3`):
  - streamed outputs exact;
  - max_tokens cuts;
  - client disconnect mid-spec;
  - 6 concurrent requests;
  - EOS cut.
- **`tests/test_delta_codec.py::test_delta_roundtrip_dspark_spec`:** `spec` round-trips every step.
- **After the main merge:** tests/test_pipeline, test_scheduler, test_delta_codec, test_service_stub,
  test_engine_warmup, test_cp_attn_index, test_hostpack and the dspark stub / service tests pass (56). The engine
  subset passes (10): pipelined == serial, StepLoop pipelined, dp groups block 4 CP, batched == solo, SP prefill,
  fused set_option.
- **Regression:** the existing scheduler / service / delta / warm-up suites pass (52 tests).
  - dp CPU tests (dp groups vs RefOps block 1 / 4 CP, SP prefill, whole-step decode, batched == solo): 7 / 8 pass on
    the branch and on its base alike.
  - The one failure, `test_whole_step_decode_equals_blocks[16-2-kvsg8]`, is a 600 s join timeout of its 32 ranks at
    2 CPUs (exitcode None), the same on base.

**Graph keys (`tools/graph_keys_cpu.py`):**
- The lite backend's `cache_key` changes with source line positions: one comment line added at the top of
  `neuron_ops.py` changes every key, while the same commit twice gives identical keys.
- So a byte-identical key across any edit of `neuron_ops.py` is not possible, engine2's own edits included.
- **On the branch** (block 4, cp_fixed_pages 128): every case is IDENTICAL across the 8 ranks (decode B1 / B1-g1,
  prefill, SP prefill).
- **The plain decode block graph's FX code equals the base's** on every rank, except one NKI wrapper's
  `constant_args_key`: a hash that moves with source lines of the shifted `cp_attn.py`.
- **19 graphs on each side**, with the same labels and input shapes. decode-B8 errors identically on both
  (pre-existing).

**Device items for engine2's loads** (after main; no full-model job from dspark):
- (a) Warm-up with `dspark_n=3`: compile time and HBM for the spec graphs. The drafter shard (~0.6 GB/core) and the
  extra region graphs.
- (b) decode_bench verify-step timing at S = 2 / 3 / 4 against plain, at C1's buckets.
  - Prediction: base + 3.8 / 6.1 / 7.5 ms MoE + ~1 ms local all-gather + 0.5 ms CP + the drafter ~1.5 ms.
- (c) The C1 fr gate with dspark on: device tokens vs plain device greedy, and the tiered gates.
- (d) A short C1 service run with real acceptance: log `spec_steps` / `spec_accepted` / `spec_tokens` from
  `/state`.
- (e) Optional: a Tq = 8 one-group xprobe (does the multi-row bug also hit query rows?).

## 9. First device results (j331, engine2) and drafter v2

**j331** (main 25edc11+, drafter at `/scratch/models/ergo/dspark`, C1 profile, decode_bench C1 B1):

| verify step, ms (2 samples) | S = 2 | S = 3 | S = 4 |
|---|---|---|---|
| 8k | 72.3 / 74.0 | 74.4 / 76.0 | 74.2 / 75.2 |
| 128k | 72.5 / 73.2 | 75.7 / 75.4 | 77.4 / 80.9 |

- **Plain C1 in the same job:** serial 46.1-47.5 ms, pipelined 42.2-42.9 ms.
- **HBM:** 20.44 -> 21.20 GiB per core with the drafter.
- **The drafter's synchronous `after_step` was 19.0-19.9 ms in every cell** (predicted ~1.5). It ran two regions
  (context write, proposal) with ~9 separate host-to-device transfers, launched only after the host had read the
  target's tokens back, then read the drafts back.
- **Without it, the verify step is 53 / 55 / 55 ms at S = 2 / 3 / 4 (8k)**, within the model's 54.3 / 56.6 / 58.0
  (section 4 without the drafter). The S-independent ~5 ms is the torch local path on the fused weights (~3.5),
  the local K/V all-gather (~1) and the CP rows (~0.5).
- **Service (C1, dspark_n = 3): OOM.** nrt_tensor_allocate status=4 in `_ctx_write`, during a ~55k-context
  request's 1024-row prefill chunks mixed with decode rows. The context write stacked every row's target-layer
  outputs ([5, R, H] fp32, R up to 2048: 0.3 GB transient). R = 2048 was not a warmed shape, so a NEFF was loaded
  at runtime. Warm-up itself was fine: 44 cases, ready at 660 s.

**Drafter v2** (this section's commit):
- **One region per step** (`spec_body`), launched in `ErgoEngine._forward` right after the target's last block on
  its device head pair, before the host reads the tokens back.
  - The accept runs on device: tokens g from the pair, with the host's tie rule; k = the leading drafts equal to
    g.
  - The proposal uses k-selected positions / RoPE tables, built on the host into one packed int64 and one packed
    fp32 input.
  - The host's planning, two transfers and the launch overlap the target's device time. One read-back of
    [drafts | k | g] follows the tokens.
- **Chunked context write at fixed shapes.** CH_DEC = 8 rows per DP group for decode / verify steps and CH_PRE =
  256 for prefill chunks; rows outside the ring window are skipped. Transient memory and graphs no longer depend
  on R or the context.
- **`markov_w1` is vocab-sharded** like the LM head. The anchor's row comes by one all-reduce; each Markov step's
  winner row rides the (max, argmax) all-gather. This saves 0.13 GB per core.
- **Verify blocks only at the full n.** When the budget would cap it, a plain decode step runs instead (no
  S = 2 / 3 graphs at the end of a request).
- **decode_bench "dspark" rows** now carry the drafter's host split (plan / launch / read-back ms) and one synced
  per-region profile (`regions.dspark_spec` = the drafter's device time).

**Expected after v2:** drafter ≈ its device time (~2-4 ms), so S = 4 ≈ 57-59 ms. With tau 2.9-3.5 that is 49-61
tok/s, against 42 ms (23.8 tok/s) pipelined plain: 2.1-2.6x. Pipelined verify (part 2) is still to come on top. To
be measured: engine2's next load (decode_bench "dspark" + the C1 service cells).

## 10. Device drafts fixed (j338 dump, j346) and the drafter's cost by window (j338, j340, j346)

**Zero acceptance after the sentinel fix** (j338 service, records alone: 1093 verify steps, 0 drafts accepted).
- **The dump:** g and k from the device equal the host's. The drafts are always [0, 0, x], and x is usually the
  right **d3**, the target's token 3 positions after the anchor. So the context write, ring, captured rows, draft
  layers and LM-head shard work; only the ids of Markov steps 1-2 are lost.
- **j346** (`bench_drafter --check`: synthetic, 64 ranks, real drafter weights, no target weights) compares one
  step's device regions with the same functions run eagerly on CPU (gloo) on read-back copies of the weights,
  ring and inputs.
  - j338's head on device gives [0, 0, d3], CPU [d1, d2, d3], on all 64 ranks at all 5 configs.
  - Padding the gather payload alone doesn't fix it.
  - The carry head equals CPU exactly. So does the whole fused region at windows 4096 / 2048 / 1024 and with
    kt 0 (layers: x rel. diff 0.02-0.03 in bf16; k / g exact).
- **Mechanism** (`dbg` variant): values consumed right after each gather (the max, the winner shard) are right.
  The earlier gathers' outputs read only at the region's end come back 0.0, and only the last gather's survive.
  This is the signature of engine2's multi-row block bug (docs/perf/multirow-block-decode.md). A tiny region of
  3 chained gathers read late is exact (j344 `late*` probes), so a bigger region is needed to reproduce it.
- **Fix** (3322830): the ids so far ride every step's gather payload, and the output is read from the last
  gather only. The payload is padded to 128 fp32 (512 B).

**Drafter cost by window, ms per synced region** (n = 3, S = 4, context 8k):

| source | window | ctx | layers | head |
|---|---|---|---|---|
| j338 engine (v2.1, real step) | 32768 | 2.44 | 13.03 | 2.03 |
| j338 engine | 4096 | 2.39 | 3.77 | 1.61 |
| j340 bench (v2.1) | 32768 / 4096 / 2048 / 1024 | host skew | 13.09 / 5.57 / 4.66 / 3.57 | 2.13 / 2.01 / 2.17 / 1.60 |
| j346 bench (carry head, merged all-reduce) | 4096 / 2048 / 1024 | host skew | 5.37 / 4.10 / 3.60 | 1.91 / 1.62 / 1.69 |
| j346 bench, K ring row-major (kt 0) | 1024 | host skew | 3.24 | 1.68 |

- **The ring scales at ~0.33 ms per 1k slots** over the 5 layers. The layers' fixed part is ~3.2 ms in the bench
  at window 1024; it is lower in the engine (3.77 at 4096 there vs 5.4-5.6 in the bench).
- **The bench's ctx (10-24 ms) and fused (17-46 ms) numbers are host skew, not device time.** The 64 ranks' input
  transfers and launches on a shared, contended host make the first collective region wait for the slowest
  rank. The engine's ctx is 2.4 ms. Only the bench's layers / head columns and its window scaling are used.
- **markov_w1 replicated:** head 1.60 vs 2.13 ms sharded (j340, window 32768), for +0.25 GiB per core.
- **Verify step in the engine (j338, S = 4, 8k):** 66.5 ms with the 32k ring, 57.6 ms with 4096. Plain C1 is
  45.6-46.4 ms serial and 42 ms pipelined.

**Ring / acceptance (CPU, exact, `tools/dspark_accept.py`, n = 3):**

| window | agentic set (6 records, contexts 338-1412) tau(3) | long set (2 records, ~13.8k-token prompts) tau(3) | tokens per ms, long set (step 55 + drafter) |
|---|---|---|---|
| full (32768) | 2.900 | 3.237 | 3.237 / 66.5 = 0.0487 |
| 16384 | | 3.237 (covers the whole context) | 3.237 / 61.7 = 0.0525 |
| 8192 | | 3.131 (-3.3%) | 3.131 / 59.0 = 0.0531 |
| **4096 (default)** | | 3.056 (-5.6%) | 3.056 / 57.6 = **0.0531** |
| 2048 | | 2.938 (-9.2%) | 2.938 / 56.9 = 0.0516 |
| 1024 | 2.900 | 2.851 (-11.9%) | |
| 512 | 2.907 | 2.809 (-13.2%) | |

- **Short contexts lose nothing down to 512.** Long contexts lose ~1.5% per halving down to 4096, then more.
- **Window 4096 and 8192 tie on tokens per ms** at long context; 4096 is better at short contexts and smaller.
  `DEFAULT_WINDOW = 4096` (f86b7b7, the lead's rule: 2048 only if it lost <= ~3%); ERGO_DSPARK_WINDOW overrides
  it (0 = 32768).
- **Rejected: an approximate one-gather Markov head**, the argmax only over each vocab shard's top-k by base
  logit, which would save 2 world gathers. Long set tau(3): 2.634 at top-4 (-18.6%), 2.497 at top-2. Even tau(1)
  drops (1.873 -> 1.793): the Markov term often promotes a token outside a shard's top-4.

## 11. Next (design; build once engine2's multi-row block fix is confirmed): S = 7-8 verify + adaptive N

**Why.** With the NKI ring kernel the drafter costs ~3 ms per step at the trained window, and pipelined verify
(part 2, j358) brings the C1 verify step to 53 ms p50 at 3.16 tokens per step, ~60 tok/s per user. More drafts per
step are the next lever. On CPU, tau(7) is 3.949 against tau(3) 2.900 on the agentic set (+36%), and 4.391 against
3.237 on the long set (+36%). The sim (v10) puts S = 8 at +2-6% on P90 and +19% on the median. The cost is a verify
step with 2 rows per DP group, which hits the multi-row block bug (rows > 0 of a collective's output read late in a
large region come back wrong; docs/perf/multirow-block-decode.md). That is why it waits for engine2's
carry-forward fix at R >= 2 rows per group, block 16.

**Layout (S = n + 1 <= 2 * dp).** Pieces t and t + dp share group (owner + t) % dp, as rows 0 / 1. That keeps
today's one-piece-per-group order for t < dp, and the second row is the piece dp positions later.
- begin(): the decode launch at B = 2 rows per group (attn_rows bucket 8, as today's verify launch).
- `_spec_begin`'s gathered local write slots `[dp * B]` already index by g * B + b.
- The CP decode index takes 2 rows per group: Br = Bt; under cp_fixed_pages the shapes are fixed.
- Local layers: the verify path's gathered K/V write covers all S pieces. Causality comes from each row's own
  position bound (kpos / lens), as for one row.
- MoE: R = 2 rows per group, the decode row bucket 8, one MoE graph more than today's 1-row verify.
- Head: Ts = bucket(2) rows per group in the pair. The drafter's prow and pieces maps index (group, row).

**Drafter.** N = 7 is the drafter's trained block, anchor + 7 masks.
- The ring kernel takes N * gq = 28 query rows (<= 128).
- prop_layers' cost grows by ~N / 3 in its tiny matmuls, which is noise.
- The Markov head's N sequential world gathers grow from 3 to 7, about +4 x the per-gather cost. j349-style queued
  timing of the head at N = 7 decides whether to fold steps (the ids already ride the payload).
- The accept compares S - 1 = 7 drafts. Pipelined verify's k-variant stacks grow to 8, so begin() builds 8 variants.
  Its host cost must stay hidden (decode_bench "ahead" host_ms, 4caa367). If it shows, cache the per-piece CP page
  lists across variants: variant k only moves the last page.

**Adaptive N (per step, from the calibrated confidence head).** On CPU, predicted vs observed acceptance by
quintile is 0.48 / 0.54, 0.75 / 0.78, 0.93 / 0.97 and 1.0 / 1.0.
- The drafter region also outputs c_i = sigmoid(proj . [h_i ; w1[prev_i]] + b) for its N drafts (draft_ref.sample's
  `conf`, now dropped). That adds N fp32 values to the read-back, which costs nothing.
- Expected tokens for a block of n drafts: E(n) = 1 + sum_{j<=n} prod_{i<=j} c_i.
- The host picks S in {1 (plain decode), 4, 8}, the warmed graph sets, maximising E(S - 1) / step_ms(S).
  step_ms comes from a small per-profile table measured by decode_bench (today ~40 / 53 / ~56-58 ms at C1).
- Short, low-acceptance turns then fall back to S = 4 or plain decode and no longer pay the 8-row step. That's the
  P90 protection the sim asks for.
- Pipelined: the ahead step N+1 is built before N's confidences are back, so it uses N - 1's (one step of lag).
  When the choice changes S, the streak drains (schedule_ahead declines, as for a budget change), and the next step
  runs serially at the new S.
- Scheduler: DSparkScheduler gets `n_for(r)` from the latest SpecOut.conf in place of the fixed prof.dspark_n.
  Warm-up: spec_verify / spec_ahead at both S.

**Build order** (after the fix is confirmed on device):
1. S = 8 serial verify on CPU (8-rank tests: tokens == plain greedy) + device decode_bench S = 8.
2. Pipelined S = 8 (8 k-variants).
3. The confidence output + adaptive S with a CPU test where low-confidence turns pick S = 4 / 1.
4. The C1 service A/B (fixed S = 4 vs adaptive {1, 4, 8}) on records + the AgentX trace, judged on P90 tok/s.

## 12. Batched DSPARK for C32 on the block=1 decode path (design; CPU pieces default-off)

**Why.** The sim (v10.5) ranks batched DSPARK S = 4 on block=1 as the biggest C32 lever: +90% in its closed loop,
1,051 -> ~1,990 tok/s/chip. A C32 decode step at block=1 is dominated by per-layer region overhead (~106 of ~181 ms
at ~14 rows in j382), and the MoE (256 experts, top-8) stays weight-bound well past 128 rows. So verify rows add
much less time than the tokens they bring. The multi-row block bug does not apply: block=1 regions are correct
at R > 1 rows per group (engine2's j389 left block 16 broken, and C32 runs block=1).

**Bound** (tokens per step / step time, against a plain step):
- Plain: B decoding sequences (~14 at the j382 median) give B tokens in ~181 ms.
- Verify: each sequence brings S = 4 rows (its n = 3 drafts), so 4B rows, and emits tau(3) ~3.0 tokens. Device C1
  measured 3.10-3.16; C32 contexts at a 4096 draft window give ~3.0, range 2.9-3.1.
- The step cost of 4B rows per step is j399's measurement: block=1 v1cpsg-c32, B 4 / 8 / 16 / 32 / 64 per group at
  128k. Until it lands, the sim's estimate is 225 ms (verify rows sharing a sequence's KV read) to 265 ms (no
  sharing, which is today's kernels) at 32 rows per group, plus a ~5 ms drafter.
- So 14 sequences go from 14 tokens / 181 ms to ~42 tokens / ~230-270 ms, ~2.0-2.5x per step.

**Engine (dspark).**
- **Packing:** a tracked rid's n + 1 pieces are consecutive one-token decode rows in its own group, at pos .. pos + n
  (scaffold's BatchSpecScheduler, 4498469). The block=1 decode path already writes every row's K / V before any
  row reads (attn_body: index_copy_ then index_select, kpos <= qpos per row; the CP decode writes first too), so a
  piece sees its predecessors in the same launch without the C1 gathered write. `_spec_begin`'s gathered write
  slots apply only to SP verify (pieces spread over groups); same-group pieces take the plain path.
- **Captures:** every tracked rid's rows feed the drafter's context write (`caps` from the per-layer outputs, as
  today).
- **Drafter: multi-slot rings.** `dspark_max_track` slots (32) of RT = window + 128 each, flattened: K [kvh, D,
  slots * RT] (kt = 1), V [slots * RT, kvh, D], RP [slots * RT].
  - At C32's window 4096 that's ~11 MB per slot per rank, ~0.35 GB at 32 slots.
  - A rid -> slot map on the host: a free list, freed when the rid ends or stops being tracked.
  - Context write rows carry global slot indices s * RT + pos % (RT - 1).
- **Batched proposal:** B tracked rids x N query rows through the TP16 draft layers. Each rid's queries attend only
  its slot's window: torch reference by a per-rid gathered ring; on device, attn's ring kernel with a batch / slot
  index (a kernel extension).
- **Device accept per rid:** g [B, S] from the head pair's per-piece rows, k [B] = leading matches against the
  drafts sent, anchors g[b, k_b], positions per rid.
- **Head:** the LM head on B x N rows. The N Markov steps run for all B at once; the ids ride every world gather
  (the carry pattern), payload [B, 2 + r + N] per rank.
- **Output** [B, N + 1 + S] -> one SpecOut per tracked rid.
- **Pipelining:** off at C32 (scaffold's scheduler declines multi-rid schedule_ahead).
- **Default off:** profile `dspark_batch` = 0. The drafter attaches with `max_track` slots only when dspark_batch > 0.

**Scheduler (scaffold, on main at 4498469):** BatchSpecScheduler. Which rids speculate, the per-group row budget
(`dspark_batch_rows`), prefill interplay (verify steps count as decode steps for prefill_every / decode_target),
per-rid accept / rollback (pos += k + 1; rejected positions' KV is overwritten next step; pages stay to pos + n),
EOS / length / cancel inside accepted runs.

**Levers after the basic path:**
- A shared KV read across a sequence's verify rows: one multi-query row per sequence in the CP decode kernel, an
  attn change; the sim prices it at +5%.
- Adaptive n from the confidence head (section 11).
- The trained window for long C32 sessions, if HBM allows (32 slots x 84 MB = 2.7 GB per rank at 32768: no; ~8k at
  most).

**Build order:**
1. Same-group verify pieces on the 8-rank CPU engine (block 1) with oracle drafts and several tracked rids:
   tokens == plain greedy.
2. The multi-slot drafter (torch reference path) with drafter parity per rid against draft_ref.
3. Batched device accept / head.
4. A 4-layer device check, then j399-priced decode_bench rows (verify rows per group at B x S), then the C32 fr gate
   with engine2.

**Status (2026-12-06): build steps 1-3 on main (8ddc020..fbe271e, default off); the 4-layer device check passed (j438).**
- Code: `ergo/dspark/batch_drafter.py`:
  - `BatchDrafter` keeps one ring slot per tracked rid (LRU reuse). The torch ring path is used on device until attn's
    ring kernel gains a slot dimension.
  - One region per step (`spec_body_b`): the context write of every tracked row, then the batched accept, layers and
    Markov head with the carry. B is fixed at the `max_track` bucket, so there is one drafter graph per decode row
    bucket.
- Engine (engine2-reviewed): begin / `_head_rows` key row spans by (rid, start), and `_head_tokens` fills
  `pieces_at`. `_spec_begin`'s gathered write is skipped for same-group pieces. The runner attaches `BatchDrafter`
  when `dspark_batch > 0`.
- Warm-up: `specb_verify` runs at every `DECODE_ROWS` bucket up to `dspark_batch_rows` (C32's batched env: 8 / 16 / 32),
  plus `ERGO_DECODE_ATTN_ROWS` buckets when that env is set. `specb_mirror` runs per tracked prefill row bucket. With
  attn's shared KV read (`ERGO_CP_SHARED_S` = n + 1), each bucket also gets a case with r / S - 1 blocks + S plain
  rows per group: the index's second group bucket, G = Bt / S + dp (S - 1).
- CPU proof (`test_dspark_batch_cpu`; 8 ranks, CP, block 1, 5 requests, `max_track` 4):
  - Tokens == plain greedy with oracle drafts: 40 verify blocks, 62 accepted.
  - The same with the shared KV read (`SHARED_S` = 4, after the whole warm plan, no graph on demand).
  - The same with the drafter's own drafts. Its proposals == draft_ref per rid: 98 / 98.
- Step cost (j415, served C32 config, block 1, 128k): 157 / 169 / 241 / 323 ms at 4 / 8 / 16 / 32 rows per group.
  moe's one-pass decode MoE (j417) and attn's shared KV read (j420-j422: -40 to -57 ms per verify step) come on top.
  The sim (v10.7) puts the closed loop at 2,078 tok/s; 2,153 with one-pass; 2,379 with the shared read.
- Device check (`ergo/dspark/device_check.py`, j438): passed.
  - Setup: truncated real shards (4 layers), C32 profile + `dspark_batch_env`, 8 requests (120-5200 tokens) x 40
    tokens.
  - Every mode gave plain greedy's tokens, for all 8 requests:
    - batched verify with scheduler-injected oracle drafts: 115 verify blocks, 180 accepted;
    - the same with the shared KV read (`SHARED_S` = 4), loop rows and loop merged;
    - the drafter's own drafts: 288 blocks, 0 accepted, as expected, since the truncated engine gives the drafter
      zero captures for the target layers it lacks.
  - This proves the same-group pieces' write-then-read on device at block 1, and the shared index with them.
- Drafter cost on device (j454; synthetic drafter-only bench, `bench_drafter` "batch" configs, 64 ranks; queued
  device ms per step, the plan fixed):

  | drafter | ring path | ms per step |
  |---|---|---|
  | batched, 32 slots, window 4096 (C32: 8 rids x 4 rows per group) | torch (per-slot gather + einsums) | 13.5 |
  | batched, 8 slots, window 4096 | torch | 7.5 |
  | C1, 1 rid, window 32768 | attn's NKI ring kernel | 3.3 |

  - The host plan adds ~2.1 ms at 32 slots (0.5 ms at C1).
  - That is ~5% of a batched C32 verify step (j415: 323 ms at 32 rows per group, ~250-280 ms with the one-pass MoE
    and the shared KV read): below the ~10% bar for a ring-kernel slot dimension (lead).
  - Scaling: ~0.25 ms per slot over a ~5.5 ms fixed part. A slot-batched NKI ring kernel would save part of the
    per-slot ~6 ms (a ~2-3% lever).
  - The synced numbers (27 / 35 ms) are host-skew bound on the contended host, as C1's (18.8 synced vs 3.3 queued).
  - The no-collective stand-in is slower here (32.5 ms; its `repeat` makes world-sized copies of the batched head
    payload), so the queued run gives no collective share.
- C32 fr gate (j491, FP8 C32 profile + dspark_batch): passed, A 0 / B 1 / C 14 (base FP8 C32 j458: A 0 / B 3 / C 12);
  3.20 tokens per verify block; 58 warm-up cases (cap 60), 0 ON-DEMAND. Two runs then died:
  - j491: HBM. Post-warm-up 22.79 GiB vs 21.90 without batched DSPARK; a 131k SP prefill's MoE region could not
    allocate 32 MB on three peers. Fix (lead / scaffold): `dspark_batch_global_pages` = 3600 when batched DSPARK is on
    (j498: 22.64 GiB). Drafter HBM per rank: layers 340 MB, rings 346 MB (32 slots x window 4096), fc 42 MB.
    `ERGO_DSPARK_RING8=1` (FP8 rings, default off) halves the rings (-168 MB) at tau(3) -0 to -2.4% (CPU accept, window
    4096: long set 3.081 -> 3.008, agentic 2.900 -> 2.900); window 2048 would cost -3.9% for the same memory.
  - j498: `BatchDrafter.release` (a new rid displacing an old one when all 32 slots are taken) did an eager
    `index_copy_` on the region-shared ring position tensor: "Can't call ReserveSpace on shared storage" on device.
    Fixed in 7c0baed (read back, clear, whole-tensor `copy_`, as `reset`); j506 checks it at 4 slots for 8 requests.
- Determinism on FP8 global KV (j483, j493, j500; 4 layers, 8 requests x 40 tokens):

  | KV | batched verify (any mode) vs plain | plain, each request alone | plain, 4 extra neighbours |
  |---|---|---|---|
  | BF16 (j438, j500) | exact | exact | exact |
  | FP8 (j483, j493) | rid 4 @ 35, rid 7 @ 30 | rid 4 @ 35, rid 7 @ 30 | exact |
  | FP8 + `ERGO_KV8_BF16IN=1` (j493) | rid 4 @ 35, rid 7 @ 30 | rid 4 @ 35, rid 7 @ 30 | exact |

  - Batched verify adds no nondeterminism of its own: its tokens are the request's tokens when it decodes alone. Plain
    FP8 decoding itself depends on batch composition at low-margin positions; BF16 does not.
  - Not the KV bytes: on CPU (test_batched_verify_fp8_kv_committed_bytes) a verify step's rejected draft rows never
    touch committed slots (one scale per token and KV head, own-slot writes); committed E4M3 bytes equal plain
    decoding's, the fp32 scales differ by <= 7e-7 (float noise of the token's own K / V), and 0 with
    `ERGO_KV8_BF16IN=1`. On device that flag changes nothing, so the sensitivity is elsewhere in the FP8 decode path
    (attn / engine2 to localize). The fr tiers judge it (j491 passed).
