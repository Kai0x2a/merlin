# Known Dead Ends & Trainium2 Lessons (`merlin/serving/haru_4b`)

Hardware-verified pitfalls discovered during the `higurashi-ai/Haru-4B` bring-up on `trn2.3xlarge` (`neuronx-cc 2.29`, `libtorch-neuronx-lite 2.13`, `nrt 2.36`, LNC=2):

1. **`F.conv_transpose1d` fails `neuronx-cc` at `B > 1` (`[NCC_IDLO901]`):**
   - Compiling VibeVoice `Decoder` with `F.conv_transpose1d` succeeded at `B=1` but failed at `B >= 2` with `DataLocalityOpt assertion error: macro does not contain all axis!`.
   - **Resolution:** Replaced `CausalConvTranspose1d` (`kernel = 2 * stride`) with an exact `torch.matmul` + overlap-add formulation in `codec.py`. Works for all `B >= 1` and improved `B=1` decode from `4.84 ms` to `4.44 ms`.

2. **Fusing GatedDeltaNet recurrence (`[B, 32, 128, 128]` FP32) with BF16 projections/MLP causes a 6x–16x SBUF-spill cliff at `B >= 4`:**
   - A 4-layer fused `HybridBlock4Step` ran in `38.9 ms` (`B=1`) and `57.9 ms` (`B=2`), then collapsed to `386.5 ms` (`B=4`) and `792.4 ms` (`B=8`). Even a single fused GDN layer took `6.09 ms` (`146 ms` ×24) at `B=4`.
   - **Resolution:** Split GDN into `gdn_pre`, `gdn_rec` (VectorE mul-reduce `(s * k).sum(-1)`), and `gdn_post`. Dropped `B=4` LM latency from `386.5 ms` -> **`40.0 ms` (9.65x)** and `B=8` from `792.4 ms` -> **`49.8 ms` (15.9x)**, enabling up to `B=48` real-time LM concurrency on 1 core.

3. **Codec `B=32` spills relative to `2 × B=16` microbatches:**
   - VibeVoice Codec throughput peaks at `B=16` (`46.32 ms` = `2.90 ms/session`, `46.1 sessions / 133 ms`), whereas `B=32` takes `112.26 ms` (`3.51 ms/session`). Microbatching at `codec_microbatch <= 16` is both faster and keeps codec activation HBM bounded so KV cache dominates HBM scaling.

4. **Non-contiguous codec conv state slices force Dynamo recompilation on step 1:**
   - Returning `x[..., -context:]` / `y[..., n:]` without `.contiguous()` caused different strides between step 0 (`init_state`) and step 1, doubling compile time. Always return `.contiguous()` on recurrent states.

5. **Eager dtype casts & indexed writes on `neuron` tensors under `libtorch-neuronx-lite`:**
   - `tensor.to(dev, BF16)` and `neuron_tensor.float().cpu()` fail eager-mode dtype assertions; always cast on host (`tensor.to(BF16).contiguous().to(dev)` and `neuron_tensor.cpu().float()`).
   - Eager `tensor.zero_()` / `tensor[slot] = 0` on inference tensors outside `torch.inference_mode()` fails; use a tiny compiled mask kernel for GDN state resets and skip KV-cache zeroing entirely (`slots < pos` masks old entries).

6. **Sysfs logical-to-physical NeuronCore mapping on `trn2.3xlarge`:**
   - `NEURON_RT_VISIBLE_CORES=0` does not always map to physical cores `0,1` (observed on physical cores `4,5`). Aggregate across all 8 physical cores of `neuron0` for accurate HBM accounting.
