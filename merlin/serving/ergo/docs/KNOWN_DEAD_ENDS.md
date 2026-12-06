# Ergo on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/ergo`, check this list of ideas that have already been implemented and measured on `trn2.48xlarge` so we don't repeat them without a genuinely new angle.

| Area | Idea Tested | Result & Why It Was Dropped | Reference |
|---|---|---|---|
| **Decode MoE (C1/C32)** | FP8 activations (full `ERGO_MOE_FP8_ACT` and hybrid `ERGO_MOE_FP8_UP`) | ~0 to −12 µs/item at ~3–4% numerical error (`j295`–`j302`, `j379`); decode is weight-DMA bound, not TensorE bound. | `docs/perf/moe.md` |
| **Decode MoE (C1)** | `ERGO_MOE_FUSED_EP=1/2` (fused router + EP kernel), `ctc` column tiling, `dq`/`dpf` DMA trigger tweaks | Bitwise equal but flat or slower (`j311`, `j371`, `j378`, `j440`, `j469`). Single item is at its 64 MiB HWDGE weight-DMA floor (~121–125 µs). | `docs/perf/moe.md` |
| **Decode MoE (C1)** | `EP8×ETP8` and intra-chip `EP16×ETP4` | Slower than `EP64` whole experts (`j310`, `j336`) due to extra reduction/collective cost. | `docs/perf/moe.md` |
| **Prefill MoE (C32)** | `ERGO_MOE_PREFILL_FP8_X=1` (E4M3 rows gathered before up-proj `double_row`) | Slower (**8.0–8.3 ms** vs 7.4 ms BF16) + 2.3% output error (`j411`). | `docs/perf/moe.md` |
| **Prefill MoE (C32)** | All-to-all routed token dispatch replacing dense DP all-gather | Static worst-case safe capacity (~44 MiB/core) is nearly identical to dense DP all-gather (48 MiB), saving only ~0.2 ms/layer plus overflow complexity (`j398`). | `docs/perf/moe.md` |
| **Prefill MoE (C32)** | `ERGO_MOE_PREFILL_XPF=1` (x-row prefetch) & `block_prefill=2` | `XPF` slower (`j388`); `block_prefill=2` OOM/slower (`j296`). | `docs/perf/moe.md` |
| **Global CP Prefill** | `cp_prefill_flat` single-region chunk loop | No wall-clock gain and mismatched a token on device (`j456`); stays off. | `docs/perf/attention.md` |
| **C1 Attention** | `ERGO_ATTN_AR_ROWS=1` (real-rows-only all-reduce), FP8 attention projection weights, `fused_pm` local block | `attn_ar_rows` flat/slower at 128k (`j468`, `j503`); FP8 weights gave no speedup (`j467`); `fused_pm` was slower (`1.36` vs `1.13 ms` / 8 layers, `j508`). | `docs/perf/attention.md` |
| **Host KV Tier** | `ERGO_KV_BATCH_OPS=1` (per-page host assembly around batched transfers) & `host_write_through` | Batched host ops regressed C32 **489.9 → 405.8 tok/s/chip** (`j496`) due to host-side per-page tensor assembly; true async overlap isn't possible because Neuron D2H copies drain the queue; `host_write_through` hurt hit rate at a full host tier (+36% steps in replay). **Next angle:** contiguous block host-memory store (zero per-page assembly). | `docs/DESIGN.md` |
| **Scheduler** | Cross-DP-group follow-up migration | Caused prefix-page refcount/eviction deadlocks against shared CP global pools in replay with tiny step gain. | `docs/perf/` |
| **Host CPU** | Rewriting CPU orchestration in Rust | After scheduler heap fixes (`af970b5`, `fe31c67`), C32 host gap is **~6.7 ms** (and C1 host planning is 100% hidden behind 59 ms device verify steps). | `docs/DESIGN.md` |
