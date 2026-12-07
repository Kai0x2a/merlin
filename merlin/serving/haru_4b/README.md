# Haru-4B Full-Duplex Speech-to-Speech on AWS Trainium2

Self-contained AWS Trainium2 (`trn2.3xlarge`, 1 chip / 4 LNC=2 NeuronCores / 96 GiB HBM) serving stack for [`higurashi-ai/Haru-4B`](https://huggingface.co/higurashi-ai/Haru-4B) — a 5.27B-parameter native full-duplex spoken dialogue model operating at **7.5 Hz** (**133.33 ms** / 3200 samples per 24 kHz audio frame).

## Model Summary

- **LM Backbone (`Qwen3.5-4B` hybrid):** 32 layers (`hidden=2560`, `intermediate=9216`, `vocab=248320`, tied embeddings) — 24 GatedDeltaNet linear-attention layers (`16` key heads / `32` value heads, `d=128`, FP32 recurrent state `S`) interleaved 3:1 with 8 full-attention GQA layers (`16` Q / `4` KV heads, `head_dim=256`, 25% partial RoPE, sigmoid output gate).
- **Audio Generation Head:** 4-layer AdaLN MeanFlow MLP generating 64-dim continuous latents in 1 step.
- **Audio Codec:** Causal VibeVoice 24 kHz continuous acoustic encoder & decoder (`ratios=[8, 5, 5, 4, 2, 2]`, product = 3200 samples/frame).
- **Per-session state at `max_seq=4096` (~9.1 min @ 7.5 Hz):** `128 MiB` BF16 KV cache (8 full-attention layers) + `48 MiB` FP32 GatedDeltaNet memory + `1.1 MiB` BF16 conv state = **`177.1 MiB / session`**.

## Validated Results on `trn2.3xlarge` (Single Trainium2 Chip, BF16, `max_seq=4096`)

All results below use our two custom LNC=2 NKI kernels ([`neuron/nki_gdn.py`](neuron/nki_gdn.py), [`neuron/nki_attn.py`](neuron/nki_attn.py)) plus the Neuron-optimized VibeVoice Codec ([`codec.py`](codec.py)).

### 1. C=1 Parity vs CPU BF16 Reference (6 steps, `neuron:0`)

| Metric | Measured on Trainium2 (NKI) |
|---|---|
| Hidden state cosine similarity | **0.99965 – 0.99999** |
| MeanFlow audio latent cosine similarity | **0.99736 – 0.99995** |
| VibeVoice encoder SNR | **42.9 – 49.5 dB** |
| VibeVoice decoder SNR | **27.0 – 37.3 dB** |
| C=1 steady-state step latency (1/4 cores) | **38.39 ms p50** (`29.20` LM + `4.73` enc + `4.56` dec) — **3.47x faster than real time** |

### 2. Single-Core LM Concurrency Scaling to KV-Cache OOM (1 LNC=2 Core, 24 GiB HBM, `max_seq=4096`)

| Concurrency `B` | Baseline PyTorch LM p50 (ms) | **NKI LM p50 (ms)** | Speedup | LM Real-Time (`<133.3 ms`) | LM Tensors (GiB) |
|---:|---:|---:|---:|:---:|---:|
| 1 | 29.04 | **29.11** | 1.00x | Yes | 8.71 |
| 16 | 99.60 | **55.32** | **1.80x** | Yes | 11.36 |
| 32 | 155.03 | **71.54** | **2.17x** | Yes | 14.19 |
| 48 | 125.72 | **89.39** | **1.41x** | Yes | 17.01 |
| 64 | 156.31 | **106.79** | **1.46x** | Yes | 19.84 |
| 72 | 168.72 | **115.40** | **1.46x** | Yes | 21.25 |
| 80 | 187.38 | **123.26** | **1.52x** | **Yes (Max HBM!)** | 22.66 |
| 88 | OOM | **OOM** | — | — | KV-cache OOM (`status=4`) |

### 3. Full Single Trainium2 Chip (`trn2.3xlarge`, 4 LNC=2 Cores = 96 GiB HBM, `max_seq=4096`)

| Topology | Total Concurrency `C` | Step p50 (ms) | Real-Time (`<133.3 ms`) | Throughput (frames/s) | KV + GDN State | Notes |
|---|---:|---:|:---:|---:|---:|---|
| `DP4 Combined` (`B=1`/core) | **4** | 38.95 | Yes | 103.4 | 0.69 GiB | Lowest latency full-duplex |
| `DP4 Combined` (`B=16`/core) | **64** | **100.54** | Yes | 642.2 | 11.07 GiB | 2x previous DP4 combined RT |
| **`DP4 Combined` (`B=24`/core)** | **96** | **120.68** | **Yes** | **799.0** | 16.60 GiB | **3x previous DP4 combined RT** (zero pipeline latency!) |
| `Pipe 2x LM + 2x Codec` (`B=48`/LM) | **96** | 113.95 | Yes | 842.5 | 16.60 GiB | `88.9 ms` LM / `114.0 ms` Codec (`2x24` microbatch) |
| **`Pipe 2x LM + 2x Codec` (`B=52`/LM)** | **104** | **124.61** | **Yes** | **834.6** | 17.99 GiB | **Peak full-duplex RT on 1x Trn2** (`93.6 ms` LM / `124.6 ms` Codec) |
| `DP4 Combined` (`B=64`/core) | **256** | 287.16 | No | 910.9 | 44.28 GiB | **Max combined concurrency** (OOM at `C=288`) |
| **`DP4 LM-only` (`B=80`/core)** | **320** | **128.88** | **Yes** | **2542.7** | 55.35 GiB | **All 320 HBM-fitting LM sessions real-time** (KV OOM at `C=352`) |

## Quickstart

### 1. Tier-1 CPU Unit Tests (no Trainium2 or checkpoint required)

```bash
pip install -e ".[dev,haru_4b]"
pytest -q merlin/serving/haru_4b/tests
```

### 2. Full-Duplex WebSocket Server & Browser Demo (Trainium2)

```bash
# Single core (up to B=8 real-time, B=64 max HBM)
NEURON_RT_VISIBLE_CORES=0 NEURON_RT_NUM_CORES=1 \
  NEURON_RT_ROOT_COMM_ID=127.0.0.1:63182 \
  NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=63 \
  TORCH_NEURONX_DYNAMO_BACKEND_ONLY=1 VLLM_NEURON_BACKEND=neuron \
  python -m merlin.serving.haru_4b.server \
    --backend neuron --checkpoint /path/to/haru-4b --batch-size 4 --port 8998

# Full single Trainium2 chip (4x DP replicas -> 32 simultaneous real-time callers)
python -m merlin.serving.haru_4b.server \
  --backend neuron --checkpoint /path/to/haru-4b --dp 4 --batch-size 8 --port 8998
```

Then open `http://localhost:8998` in a browser for live microphone-to-speaker full-duplex conversation, or drive concurrent callers from the CLI:

```bash
# Concurrent WebSocket load test (4 simultaneous full-duplex callers)
python -m merlin.serving.haru_4b.cli_client \
  --mode ws --server-url http://127.0.0.1:8998 --concurrency 4 --frames 24 --speak-first

# Offline wav-to-wav full-duplex run on Trainium2
python -m merlin.serving.haru_4b.cli_client \
  --mode offline --backend neuron --checkpoint /path/to/haru-4b \
  --user-wav input.wav --reference-wav voice.wav --out-wav output.wav --speak-first
```

### 3. Reproducing Parity & Concurrency-to-OOM Benchmarks

```bash
# C=1 Trainium2 vs CPU parity & latency
python -m merlin.serving.haru_4b.bench.parity_c1 --checkpoint /path/to/haru-4b --max-seq 4096

# 1-core sweep to KV-cache OOM (LM-only or combined)
python -m merlin.serving.haru_4b.bench.sweep_concurrency --checkpoint /path/to/haru-4b --max-seq 4096 --stop-on-oom

# Full 4-core single-chip benchmark (DP4 + Pipelined 2x LM + 2x Codec)
python -m merlin.serving.haru_4b.bench.bench_4core_chip --checkpoint /path/to/haru-4b --max-seq 4096
```
