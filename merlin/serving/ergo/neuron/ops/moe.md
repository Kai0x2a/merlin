# Ergo MoE ops (Trainium2, FP8 experts, BF16 activations)

Owner: moe workstream. Contract: docs/INTERFACES.md "MoE kernel API". Device rows: `results/moe/*.jsonl`
(copied from the `ergo-bringup` job outputs named there).

## Files
| file | what |
|---|---|
| `moe.py` | torch side: `router`, `work_items` (host reference of the item mapping), `gather_rows`, `route_combine`, CPU reference `moe_block_ref` |
| `moe_layout.py` | load-time kernel layouts: `up_blocked` (kb-blocked up), `up_s2t` (squared up scales per partition), `x_items_t`, `ep_shard`, `tp_slice` |
| `moe_ffn_nki.py` | v1 kernel `expert_ffn_tkg` (one item per loop iteration, down scale in-kernel) - control |
| `moe_ffn2_nki.py` | v2 kernel `expert_ffn` (G items per iteration, optional pre-transposed x, down scale in the combine) |
| `../bench/bench_moe_ffn.py` | device microbenchmark (NRT device time), `--kernel v1/v2`, `--variants` probes |
| `../bench/probe_hw.py` | TensorE / DMA probes (matmul orientation, double_row FP8, DMA modes) |
| `../bench/neff_sim.py` | device-free neuronx-cc perf-sim of a kernel |

## Model facts that shaped the kernels
- FFN = `down(relu(up(x))**2)` everywhere (no gate, no SiLU). Expert output RMSNorm per route before the weighted
  sum, so routes of different experts cannot be pre-summed across ranks in expert-TP (the norm needs the full y).
- MXFP4 -> FP8 with one power-of-two scale per output channel is exact (results/moe/fp8_scale_exactness.jsonl), so
  TensorE consumes the FP8 bytes directly and the scale is applied after the contraction:
  up scale as `scale**2` folded into the h transpose (relu2 is 2-homogeneous, scale > 0), down scale per output
  column (v1 in-kernel, v2 in `route_combine` after the cross-program / cross-rank fp32 sum).

## Kernel dataflow (v1/v2, "W-moving")
Tokens of an item (Tb <= 128) on partitions; FP8 weights are the MOVING matmul operand, 512 columns per matmul.
LNC2: program p takes the intermediate half. Per item and program: up = 64 row blocks x Ih/512 matmuls, relu2 (fp32,
one bf16 rounding), Ih/128 transposes to h^T (x up_scale^2), down = Ih/128 x H/512 matmuls, fp32 out.
Weight DMAs: HWDGE with the expert id as runtime `scalar_offset` (GLM's device-proven 2-D form), 2 queues.

## Device findings (2026-12-02)
- j7 (v1, row-major up): correct on device (rel err <= 1.6e-4 vs fp32 emulation). Whole expert (I 4096, 64 MiB):
  ~187 us per item + ~15 us per call = 362 GB/s per LNC2 core; independent of Tb 4..32; 4 cores of one chip
  concurrently: same time (not HBM-bound). Small I shards had a ~95 us per-item floor (64 small up DMAs).
- j13 (v1, kb-blocked up): small-I floor down to ~52 us/item (I 256). Probes at I 4096 (per item, marginal over
  n 1->4): full 187 us, noload (TensorE + rest, no weight DMA) 150 us, thin (DMAs, 2-column matmuls) 157 us,
  static-offset DMAs 183 us, default-mode static DMAs 168 us. => TensorE (~293 ns per 512-column FP8-moving
  matmul, not the 213 ns of 512 cycles at 2.4 GHz) and the dynamic HWDGE stream (~214 GB/s per physical core) are
  both near the limit; HBM would allow ~93 us per item.
- j14/j17 (v2): G items per loop iteration and pre-transposed x cut the small-I per-item cost to ~18-21 us (I_l
  64-256), 28.5 us (512), 51 us (1024), 80 us (2048), 143 us (4096). Probes: TensorE ingests FP8 weights at ~275 GB/s
  per physical core in either orientation (weights moving 237 ns / [128 x 512]; weights stationary 60 ns /
  [128 x 128]); FP8 double_row with weights moving streams 2x (236 ns / [128 x 2 x 512]) but needs E4M3 activations
  (~2.4 % relative error per expert output on a real expert, vs 0.1 % for BF16: not enabled). DMA reaches ~650 GB/s
  per LNC2 core with 8 KiB runs; SWDGE does not help.
- j22: software pipelining items in TensorE program order (`pipe`) and narrower down passes (`hq` 1024) are slower;
  defaults stay (pipe off, hq 2048).
- j23: router (nkilib 83-100 us, torch 52-91 us) and torch combine (72 us .. 2 ms) are far too slow on device ->
  `moe_router_nki.ergo_router` and the fused EP kernel `moe_ep_nki.moe_ep_decode`.

## EP decode kernel (`moe_ep_nki.moe_ep_decode`, the C32 layout)
All-gathered tokens in, per-token fp32 partial out. Items = local experts (Tb = T); rows gathered by SWDGE vector
offsets from `x_all` (pad -> the zero row), expert FFN as in v2 (programs split I), each program scatters its fp32
partial rows into its plane of a compact route buffer (zeroed first; pad rows -> a dump row). After `core_barrier`,
program p sums both planes for all compact rows, applies the down scale (vector-offset gather of ds rows), the
RMSNorm (sum of squares over the full H on ScalarE), the expert norm weight for its H half, bf16 rounding, then the
token sum on TensorE with a weighted one-hot [RC, T] (bf16-exact weights x bf16 o, fp32 PSUM) and writes its H half
of `out`. CPU: simulator tests (T 5/8/16, G 1/2) and BIRSim at the real shape (rel 7.9e-5).

## Timing method
From 2026-12-02 late (operator rule) device rows are wall clock only: `pipelined_ms` (back-to-back, 8 in flight)
and `latency_ms` (synced). Earlier rows (j7-j22) are NRT system-profile device times.
- j44/j45 (wall clock, repetition slopes): EP per active expert 150-158 us; the epilogue cut (no HBM zero-init,
  valid-row oob-skip gathers into zeroed SBUF tiles, prep at kernel start, one plane tensor per program: a -1 index
  inside a shared [2*(RC+1), H] tensor would address the other plane's dump row, GLM's round-15 lesson) brings the
  post-barrier epilogue to 34-47 us; on-device base ~70 us. `ergo_router` 14-19 us per call.
  Device placements of 16+ cores currently include the stuck /dev/neuron1 (cores 4-7): jobs use --gpus 4.
