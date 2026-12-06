# Trainium2 / `neuronx-cc` Pitfalls & Lessons Learned

Cross-project hardware and compiler lessons captured during VibeSys bring-ups on `trn2.48xlarge` (Neuron SDK 2.33, LNC=2). Share knowledge here without coupling package code.

1. **Never read a collective's output after a later collective inside the same compiled region:**
   - Observed in multi-row decode block regions (`block=16`, `layer_region=1`) and split-gather MoE routing. When tensor `T` produced by collective #1 is kept live across collective #2 and read afterward inside one compiled region, `neuronx-cc` can reuse/clobber its buffer on rows > 0.
   - **Rule:** Consume every collective's output immediately before issuing the next collective, or pack co-needed tensors (e.g., `[q | k | v]` or `[rows | rmask]`) into a single collective.

2. **CPU / NKI simulator exactness does NOT guarantee on-device `neuronx-cc` exactness:**
   - Example: a `[.., 2]` `index_select` + slice change in `prefill_tables_dev` passed every CPU and NKI simulator test bit-identically, yet lowered with `0.68` relative error on Trainium2 at `R=64` (`T=256`).
   - **Rule:** Every default-path change requires a real device equality check at the served bucket shapes (e.g., `cp_check --scenario fr-restart`) before merging.

3. **Do not use constant-foldable keep-alives (e.g., `int_bits * 0`):**
   - `neuronx-cc` constant-folds `x * 0` and dead-code-eliminates the entire upstream kernel/DMA stream (which invalidated multiple DMA probes and risked dropping scratch-output writes).
   - **Rule:** Use a non-foldable runtime zero (e.g., finite scratch element × output element × runtime-provided zero tensor; see `ERGO_MOE_KEEPALIVE=rt`).

4. **Avoid `uint8` `index_copy_` for FP8 KV writes:**
   - PyTorch `uint8` `index_copy_` on Neuron incurs a massive per-layer penalty (~2.5 ms/layer vs ~0.02 ms BF16). Store FP8 pools as `float8_e4m3fn` or scatter as `int32` words instead.

5. **Host D2H / H2D copies drain the Neuron device queue:**
   - True background async D2H overlap does not work on the standard TorchNeuron runtime because `.to("cpu")` synchronizes/drains queued device work. Optimize host KV transfers by minimizing host-side Python/tensor assembly (use contiguous block stores, not per-page loops).

6. **Graph-launch floor dominates `block=1` decode:**
   - Launching ~130 separate per-layer regions per decode step costs ~150 ms of fixed overhead on `trn2.48xlarge`. Fusing layers into fewer regions (`block=16` or shifted `[MoE k + attn k+1]` regions) is a ~40–70% decode lever.

7. **CPU Gloo emulation flake (`free(): invalid pointer` in `ProcessGroupGloo::runLoop`):**
   - PyTorch functional collectives (`AsyncCollectiveTensor`) can race inside `c10d::ProcessGroupGloo` under 16–32 simulated CPU ranks. Default CPU tests to classic synchronous `dist.*` collectives (`ERGO_CPU_SYNC_COLL=1` / `MERLIN_CPU_SYNC_COLL=1`).

8. **Verify HBM headroom *after* warm-up with the largest runtime shapes:**
   - Warm-up graphs can leave ~22.6–22.8 GiB/core resident; a single mid-run on-demand compile or dynamic staging buffer can OOM one core and hang the remaining 63 ranks in a collective. Always install a peer-death watchdog and run a post-warm-up headroom probe at maximum context + batch size.
