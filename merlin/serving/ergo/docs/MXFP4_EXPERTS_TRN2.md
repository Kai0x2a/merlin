# Native MXFP4 routed experts on Trn2: 1-core unpack + matmul probe (issue #46)

**Question.** Can an NKI MXFP4-to-bf16 unpack overlapped with DMA and TensorE approach the production FP8 expert
(~125-130 µs/expert at decode)? A native MXFP4 expert is 34.03 MiB vs 64.05 MiB FP8 (+7.39 GiB/core of capacity at the
current shape).

**Code (standalone, default off, nothing in the serving path imports it).**
`neuron/ops/moe_mxfp4_probe_nki.py` (kernel, LNC2 grid of 2, one program per half of the intermediate dim),
`neuron/ops/moe_mxfp4_layout.py` (host packing from checkpoint-format `q4`/`s`, x permutation, fp32 oracle),
`neuron/tests/test_moe_mxfp4_probe.py` (CPU packing round trip, equality with `reference.mxfp4.dequant`, simulator
check of the kernel against the exact MXFP4 oracle).

## Method

A 4-bit E2M1 code (s, e1, e0, m) is placed so that `r = E2M1 * 2^-126` is a bf16 subnormal (`s<<15 | e<<7 | m<<6`),
then multiplied by the bf16 scale `2^(sb-1)` = bits `(sb + 126) << 7`. The product is exactly `E2M1 * 2^(sb-127)`, so the
bf16 weights are exact (no FP8 rounding). The K axis is permuted so one scale tile `[128, N]` serves 32 weight tiles.
Each int32 word carries 2 lanes x 4 outputs; extraction is 3 direct `shift+and` ops plus a 5-op composite for the
fourth output (four disjoint translates of the bit mask are impossible), all on VectorE, then one bf16 x bf16
multiply per block of 4 tiles.

## Results (trn2.3xlarge, LNC2, 1 chip; per expert, both programs; `neuron-bench --fixed-nc-count`, slope of 1 vs 8 items / 7)

| R (rows/item) | cores | 1 | 4 | 8 | 128 |
|---|---|---|---|---|---|
| MXFP4 compact (this probe) | 1 | 392 µs | 394 | 395 | 414 |
| MXFP4 compact | 4 | 392 | 394 | 396 | 415 |
| FP8 control `expert_ffn_tkg` (W-moving) | 1 | 193 | 199 | 200 | 222 |
| FP8 control | 4 | 193 | 199 | 200 | 223 |
| FP8 production `moe_ep_decode` (T=32, 1 core) | 1 | | ~130 | | |
| FP8 production `moe_ep_prefill` (128-row item, incl. rmsnorm epilogue + scatter-add) | 1 | | | | 433 |

1 core and 4 concurrent cores agree within 1 µs, so there is no HBM contention at 4 cores. The FP8 control is the
older W-moving kernel run back to back with the probe on the same chip; it is not the production kernel.

### Breakdown (1 core, per expert, 1-vs-8-item slopes, the `variant=` ablations of the kernel)

| Variant | R=4 | R=128 | What it isolates |
|---|---|---|---|
| full | 397 µs | 414 | |
| `dmaonly` (weight DMA, no unpack, no matmul) | **90** | 117 | HBM -> SBUF stream (34 MiB / ~90 µs, well under the DMA roofline of the FP8 kernel) |
| `peonly` (matmuls on stale SBUF, no DMA, no unpack) | **153** | 153 | TensorE (512-column streams, stationary = activations) |
| `noload` (unpack + matmul, no DMA) | 366 | | VectorE + PE |
| `noextract` (copy + multiply + matmul) | 211 | | removes the 8-op bit extraction: ~186 µs |
| `nomul` (extract + copy + matmul) | 327 | | removes the scale multiply: ~70 µs |

So DMA (~90 µs) and TensorE (~153 µs) both overlap under the unpack; the VectorE unpack (~186 µs extraction + ~70 µs
multiply, 88% VectorE active in the profile) is the critical path. Per block of 4 tiles: 6 x 0.68 µs shift+and, 2 ORs,
4.4 µs multiply. A 25%-storage layout (3 outputs per word, "ext3", timing only, not exact) is 265 µs.

Device check of the subnormal trick (a stand-alone one-op NKI kernel on trn2, not the full expert): a VectorE (and GpSimd)
`bf16 x bf16` multiply of `E2M1 * 2^-126` bf16 subnormals (all 16 codes, including the +-0.5 code whose exponent field is 0)
by `(sb + 126) << 7` scales, `sb` in [105, 127], matched the exact `E2M1 * 2^(sb-127)` bf16 bit for bit on 32768 elements,
so VectorE does not flush bf16 subnormal inputs. The full kernel's numerics were only run in the simulator.

Assumption: E8M0 scale bytes must satisfy `sb <= 128`. `(sb + 126) << 7` is the bf16 bit pattern of `2^(sb-1)`: it is
`+inf` at `sb = 129` and overflows the signed int16 intermediate for `sb >= 130`. Ergo weight scales are in the
`sb` ~ [112, 124] range, so this is not hit.

Numerics (simulator, H=4096, `kernel_bench --op moe_mxfp4_probe --backend sim --tiny`): max_abs 5.9e-3 and rel_l2 5.3e-5 (range 5e-5 to 1e-4 across seeds) against the exact MXFP4 reference (the residual is the bf16
rounding of the hidden activation, as in the FP8 path).

## 16-chip simulator projection

`merlin.serving.ergo.sim.replay` (scheduler-in-the-loop, agentx-mini) with only the decode MoE kernel time scaled by
`decode_moe_scale = candidate / production FP8` (394 / 130 = 3.03 compact; 265 / 130 = 2.04 ext3); everything else
unchanged. This scales the whole decode MoE layer, so it over-counts the router/launch share a little:

| Profile | Variant | tok/s/chip | mean decode step | ITL p50 |
|---|---|---|---|---|
| C32 | baseline | 135.3 | 169 ms | 60 ms |
| C32 | compact `decode_moe_scale=3.03` | 112.0 (-17%) | 261 ms (+54%) | 91 ms |
| C32 | ext3 `decode_moe_scale=2.04` | 122.8 (-9%) | 216 ms (+28%) | 76 ms |
| C1 | baseline | 198.7 | 38.6 ms | 77 ms |
| C1 | compact | 136.4 (-31%) | 87.2 ms (+126%) | 174 ms |
| C1 | ext3 | 161.0 (-19%) | 63.5 ms (+64%) | 127 ms |

(`python -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini --compare-cost decode_moe_scale=3.03`.)
The cost only buys capacity: no capacity-driven gain (larger resident expert set, more cache) is modelled, so the table is
the cost side of the trade, not the net. These figures replace an earlier rougher estimate (+32% / +17% C32).

## Recommendation

**No-Go as a decode speedup; borderline for capacity only.** The compact format lands at ~395 µs, at the
simulator's ~400 µs break-even; the 25%-storage variant (265 µs) is still above the 250 µs "reconsider" line. The
limiting resource is VectorE element-wise throughput (bf16 multiply 0.52 ns/element), not DMA (~90 µs) or TensorE
(~153 µs); the unpack would need to fit in fewer than ~3 element-wise passes per weight to reach the 250 µs line.
Prefill: the probe's R=128 expert (414 µs, no epilogue) vs the matched FP8 control (222 µs) is 1.9x; the production
prefill item (433 µs) also contains the rmsnorm epilogue and scatter-add the probe lacks, so an MXFP4 prefill item
would be at least ~1.5x the production one.

`kernel_bench --op moe_mxfp4_probe` supports `ref`, `sim` and `device`. The `device` backend (via
`moe_device._kern("mxfp4_probe")`) was written but not run: the measurement host has no
`libtorch_neuronx_lite`/`wrap_nki`. The table above came from `neuron-bench` on compiled NEFFs, so it is not
reproducible from the repo alone until the device backend is exercised.
