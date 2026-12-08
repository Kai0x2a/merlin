# Ergo on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/ergo`, check this list of ideas already tested and removed from the codebase so we don't repeat them without a genuinely new angle.

| Area | Idea Tested | Why It Was Dropped |
|---|---|---|
| **Decode MoE** | FP8 activations (`FP8_ACT`, `FP8_UP`) | Negligible speedup at ~3–4% numerical error; decode is weight-DMA bound, not TensorE bound. |
| **Decode MoE** | Single-kernel fused router + EP decode (`moe_ep_decode_fused`), `ctc` column tiling | Bitwise identical but flat or slower; single item is already at its HWDGE weight-DMA floor. |
| **Decode MoE** | `EP8×ETP8` and `EP16×ETP4` (`moe_etp`) | Slower than `EP64` whole experts due to extra collective/reduction cost. |
| **Prefill MoE** | All-to-all routed token dispatch (`moe_combine_nki` / Option A), FP8 activation input (`FP8_X`), `XPF` prefetch, `block_prefill=2` | Dense DP all-gather + `nki2` bf16-planes reduction is faster, simpler, and free of overflow/OOM issues. |
| **Global CP Prefill** | Single-region chunk loop (`cp_prefill_flat`) | No wall-clock gain and numeric mismatch on device. |
| **Local / Global Attention** | Real-rows-only all-reduce (`attn_ar_rows`), FP8 attention projection weights, partition-major local block (`fused_pm`), monolithic global decode (`attn_decode_mega`) | Flat or slower than the active `local_attn=fused` + `decode_gather_dyn` path. |
| **Host KV Tier** | Per-page host assembly around batched transfers (`KV_BATCH_OPS`) & `host_write_through` | Per-page host tensor assembly regressed throughput; `host_write_through` hurt hit rate at a full host tier. **Next angle:** contiguous block host-memory store (zero per-page assembly). |
| **Scheduler** | Cross-DP-group follow-up migration & MRU eviction | Cross-group migration deadlocked against shared CP pools; LRU outperformed MRU. |
| **Host IPC** | `DeltaCodec` step diffing & `hostpack` tensor packing | Direct `StepBatch` broadcast + direct tensor transfer is simpler and avoids packing/unpacking overhead. |
| **Decode MoE** | Native MXFP4 experts unpacked on VectorE (E2M1 bits to bf16 subnormal, times E8M0 scale, then bf16 matmul), `neuron/ops/moe_mxfp4_probe_nki.py` | ~395 µs/expert vs ~130 µs FP8 (`moe_ep_decode`): the kernel is VectorE-bound (≥8 element-wise ops per 128x2048 tile; a 3-outputs-per-word layout still takes 265 µs). Capacity-only (34 vs 64 MiB/expert), not a speedup. See `MXFP4_EXPERTS_TRN2.md`. Also dead: packed `float8_e4m3fn_x4` multiply (wrong results), GpSimd for the unpack (~7.5 ns/element and shares the Vector port), K=32-contraction matmuls (4x PE time), integer-domain exponent add (zero/subnormal breaks). |
