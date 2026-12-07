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
│   ├── lm.py          # Split-GDN + BF16-KV static-shape compiled LM + MeanFlow Head
│   ├── codec.py       # Compiled static-shape batched VibeVoice encoder/decoder
│   ├── engine.py      # HaruNeuronEngine (continuous multi-session slot manager)
│   └── dp_pool.py     # HaruDPPool (multi-process 4-core data-parallel pool for trn2.3xlarge)
├── bench/
│   ├── parity_c1.py         # C=1 Trainium2 vs CPU BF16 parity & latency gate
│   ├── sweep_concurrency.py # Subprocess-isolated concurrency sweep to KV-cache OOM
│   ├── bench_4core_chip.py  # Simultaneous 4-core DP4 & 2xLM+2xCodec pipelined benchmark
│   ├── results/             # Merlin Scorecard JSON
│   └── sweeps/              # Raw sweep JSON captures
└── tests/
    ├── test_reference_cpu.py
    └── test_server_cpu.py
```

## Key Trainium2 Engineering Decisions

1. **Split-GDN Compiled Regions (`neuron/lm.py`):**
   Haru-4B's 24 GatedDeltaNet layers maintain `[B, 32, 128, 128]` FP32 recurrent states (`2 MiB/layer/session`). Compiling the GDN recurrence inside the same region as the large BF16 input/output/MLP projections caused severe SBUF spilling at `B >= 4` (`386 ms` at `B=4`, `792 ms` at `B=8`). Splitting each GDN layer into three tiny reusable compiled graphs (`gdn_pre`, `gdn_rec`, `gdn_post`) plus one reusable `attn_layer` cut `B=4` LM latency by **9.65x** (`40.0 ms`) and `B=8` by **15.9x** (`49.8 ms`), while reusing just 4 small NEFFs across all 32 layers.
2. **BF16-in / FP32-accum FullAttention with In-Place KV `scatter_`:**
   Full-attention layers attend over BF16 `[B, 4, 4096, 256]` KV caches directly on the Tensor Engine (reshaped Q `[B, 4, 4, 256]` to avoid duplicating KV heads), compute scores/softmax in FP32 with strict `slots < pos` masking plus the current token's `(k, v)`, and then update `k_cache`/`v_cache` in-place via `scatter_`. Session resets require zero KV clearing because `slots < pos` masks all old slots.
3. **Matmul + Overlap-Add `CausalConvTranspose1d` (`codec.py`):**
   `F.conv_transpose1d` triggers `neuronx-cc` internal compiler error `[NCC_IDLO901]` for `B > 1`. Because VibeVoice uses `kernel = 2 * stride`, rewriting it as a single `matmul` + overlap-add is mathematically exact, avoids the compiler bug, and runs directly on the Tensor Engine (`4.44 ms` decode at `B=1`, `18.85 ms` at `B=16`).
4. **NRT Execution Queue Management:**
   Setting `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=63` and inserting a single mid-step `wait(h)` after layer 16 keeps queued launches well below NRT's 63-deep queue cap across 32 layers.
5. **Single-Chip Core Allocation (`trn2.3xlarge`, 4 LNC=2 Cores):**
   - For low-latency balanced serving: `DP4 Combined` (`B=8/core` -> **32 real-time sessions at 78.3 ms**).
   - For peak real-time concurrency: `Pipelined 2x LM (B=40) + 2x Codec (B=40 in 8-microbatches)` -> **80 real-time full-duplex sessions** (`111.7 ms` LM / `120.5 ms` Codec < `133.3 ms`).
   - For max HBM-limited concurrency at `max_seq=4096`: `DP4 Combined` holds **256 sessions** (OOM at 288); `DP4 LM-only` holds **320 sessions** (OOM at 352, 96.9 GiB peak chip HBM).
