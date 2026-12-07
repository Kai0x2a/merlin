# GLM-5.3-Flash on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/glm5_flash`, check this list of ideas already tested on device and
dropped, so they are not repeated without a genuinely new angle. Details and the measurement setup are in the linked
sections of `neuron/ops/*.md`.

| Area | Idea Tested | Why It Was Dropped |
|---|---|---|
| **Prefill MoE** (issue 17) | `fp8_prefill_ipr` / `_iprbh` at M <= 2048 | Slower on critical-rank-like routing: M 2048 (10 tiles) ipz 2542 us vs ipr 2908 / iprbh 2742. The paired row loops run an odd remainder on the sentinel tile, so one-tile slots cost two. Served (opt-in) only at 2048 < M <= 8192. See `ops/moe.md` "Issue 17". |
| **Prefill MoE** (issue 17) | Faster `moe_prefill_map_nki.prefill_map` (8-core balanced `nonzero_with_count`, no HBM bounce) | Not attempted: the whole map is ~1.1 % of prefill MoE time. Removing it entirely projects +0.1-0.4 % tok/s/chip in the 16-chip replay, and the balanced form needs an ordered element-granular merge of per-core lists. |
