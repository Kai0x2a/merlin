# GLM-5.3-Flash on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/glm5_flash`, check this list of ideas already tested on device and
dropped, so they are not repeated without a genuinely new angle. Details and the measurement setup are in the linked
sections of `neuron/ops/*.md`.

| Area | Idea Tested | Why It Was Dropped |
|---|---|---|
| **Prefill MoE** (issue 17) | `fp8_prefill_ipr` / `_iprbh` when the critical rank has <= ~12 tiles (M <= 2048, or AGENTX_UC_C1's one-group M 8192 chunk) | Slower: at 10 tiles ipz takes 2540 us, ipr 2905 and iprbh 2740 at every M. The paired row loops run an odd remainder on the sentinel tile, so one-tile slots cost two. The opt-in flag serves them only at 2048 < M <= 8192 and is recommended for AGENTX_UC_C32 only. See `ops/moe.md` "Issue 17". |
| **Prefill MoE** (issue 17) | Faster `moe_prefill_map_nki.prefill_map` (8-core balanced `nonzero_with_count`, no HBM bounce) | Not attempted: the whole map is ~1.1 % of prefill MoE time. Removing it entirely projects +0.1-0.4 % tok/s/chip in the 16-chip replay, and the balanced form needs an ordered element-granular merge of per-core lists. |
