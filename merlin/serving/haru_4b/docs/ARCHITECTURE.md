# Haru-4B Trainium2 Architecture

## Package Layout

```text
merlin/serving/haru_4b/
├── config.py          # HaruConfig, LMConfig, HeadConfig, CodecConfig (+ tiny() for CI)
├── qwen3_5.py         # Pure-PyTorch Qwen3.5-4B hybrid backbone (24 GDN + 8 FullAttn)
├── head.py            # 4-layer AdaLN MeanFlow MLP (1-step guided latent sampling)
├── codec.py           # Causal VibeVoice 24 kHz encoder/decoder (matmul+overlap-add transpose conv)
├── model.py           # HaruModel wrapper & strict safetensors checkpoint loader
├── sampling.py        # Top-k/top-p sampler, DRY repetition penalty, StreamDetokenizer
├── prompt.py          # ChatML character card + voice reference prompt builder
├── session.py         # Reference CPU DuplexSession
├── audio.py           # WAV/PCM16 I/O and resampling helpers
├── server.py          # Async aiohttp full-duplex WebSocket server & batched step-loop
├── cli_client.py      # Offline wav-to-wav harness & concurrent WebSocket load client
├── static/index.html  # Single-file WebAudio full-duplex browser demo client
├── neuron/
│   ├── runtime.py     # libtorch-neuronx-lite native backend + sysfs HBM reader
│   ├── nki_gdn.py     # Fused LNC=2 NKI GatedDeltaNet recurrence (FP16-matmul + FP32 state)
│   ├── nki_attn.py    # Fused LNC=2 NKI Flash-Decoding GQA (quadrant-packed 128x128 softmax)
│   ├── lm.py          # NKI + Split-GDN/Attn static-shape compiled LM + MeanFlow Head
│   ├── codec.py       # Compiled static-shape batched VibeVoice encoder/decoder
│   ├── engine.py      # HaruNeuronEngine (continuous multi-session slot manager)
│   └── dp_pool.py     # HaruDPPool (multi-process 4-core data-parallel pool for trn2.3xlarge)
├── bench/
│   ├── parity_c1.py         # C=1 Trainium2 vs CPU BF16 parity & latency gate
│   ├── sweep_concurrency.py # Subprocess-isolated concurrency sweep to KV-cache OOM
│   ├── bench_4core_chip.py  # Simultaneous 4-core DP4 & 2xLM+2xCodec pipelined benchmark
│   └── results/             # Merlin Scorecard JSON (no raw sweep JSONs committed)
└── tests/
    ├── test_reference_cpu.py
    └── test_server_cpu.py
```

## Key Trainium2 Engineering Decisions

1. **Fused LNC=2 NKI GatedDeltaNet Recurrence (`neuron/nki_gdn.py`):**
   `neuron-explorer` showed PyTorch `gdn_rec` (×24 layers) spilled `361 MB/layer` to HBM (`25%` MBU, `52.0 ms` at `B=48`). Our custom LNC=2 NKI kernel stores `S` as `[B, 2, 128 (Dk), 16*128 (Dv)]` FP32 (one contiguous 1 MiB DMA/row/core, triple-buffered), uses `m_u / m_o` algebraic fusion, exploits GQA key sharing (`Hk=16, Hv=32`), and casts TensorE operands to FP16 (10-bit mantissa, FP32 PSUM accum) while preserving full IEEE FP32 recurrent state. Cuts `gdn_rec` from `52.0 ms → 13.8 ms` at `B=48` and `~87 ms → 20.7 ms` at `B=80` (~4x speedup).
2. **Split FullAttn + Fused LNC=2 NKI Flash-Decoding GQA (`neuron/nki_attn.py`):**
   Splitting `attn_pre` and `attn_post` out of the full-attention graph eliminates `30.5 ms` of fused-layer SBUF spills. Our custom LNC=2 Flash-Decoding GQA kernel streams full-`S` K (`[B, 2, 2, 128, 2*4096]`) and V (`[B, 2, 2, 128, 32*256]`) in two contiguous 2 MiB DMAs (16 KiB/partition, double-buffered in SBUF), and packs the 4 query heads across all 4 × 32-partition quadrants (`[128, 128]`) so causal masking, single-pass FP32 softmax, and probability transpose use 100% of VectorE/ScalarE — reaching `451 GB/s` (`2.30 ms/L` at `B=48`, `2.98 ms/L` at `B=80`).
3. **Neuron-Optimized VibeVoice Codec (`codec.py`):**
   - `CausalConvTranspose1d` (`k = 2*s`): exact `torch.matmul` + overlap-add (avoids `neuronx-cc` `[NCC_IDLO901]` crash at `B > 1`).
   - Depthwise `CausalConv1d` (`k = 7, groups = C`): exact 7-tap shift-multiply-add on VectorE.
   - Strided downsampling `CausalConv1d` (`k = 2*s`): exact `F.linear` + overlap-add on TensorE.
   Cuts `B=24` Codec to `59.0 ms` (`54.2 sessions/core`) and `B=48` from `151.1 ms → 128.5 ms`.
4. **NRT Execution Queue Management:**
   Setting `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=63` and inserting two mid-step `wait(h)` drains (blocks 2 and 5, every 36 ops) keeps queued launches safely under NRT's 63-deep queue cap across 96 ops/step.
5. **Single-Chip Core Allocation (`trn2.3xlarge`, 4 LNC=2 Cores):**
   - `DP4 Combined` (`B=24/core`): **96 real-time full-duplex sessions at `120.7 ms`** (zero pipeline latency, 3x baseline DP4).
   - `Pipe 2x LM (B=52) + 2x Codec (2x26)`: **104 real-time full-duplex sessions** (`93.6 ms` LM / `124.6 ms` Codec, `834.6 frames/s`).
   - `DP4 LM-only` (`B=80/core`): **320 real-time LM+Head sessions at `128.9 ms`** (`2542.7 frames/s`, all HBM-fitting sessions real-time; KV OOM at `C=352`).
