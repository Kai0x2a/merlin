# Haru-4B Full-Duplex Speech-to-Speech on AWS Trainium2

Self-contained AWS Trainium2 (`trn2.3xlarge`, 1 chip / 4 LNC=2 NeuronCores / 96 GiB HBM) serving stack for [`higurashi-ai/Haru-4B`](https://huggingface.co/higurashi-ai/Haru-4B) — a 5.27B-parameter native full-duplex spoken dialogue model operating at **7.5 Hz** (**133.33 ms** / 3200 samples per 24 kHz audio frame).

## Model Summary

- **LM Backbone (`Qwen3.5-4B` hybrid):** 32 layers (`hidden=2560`, `intermediate=9216`, `vocab=248320`, tied embeddings) — 24 GatedDeltaNet linear-attention layers (`16` key heads / `32` value heads, `d=128`, FP32 recurrent state `S`) interleaved 3:1 with 8 full-attention GQA layers (`16` Q / `4` KV heads, `head_dim=256`, 25% partial RoPE, sigmoid output gate).
- **Audio Generation Head:** 4-layer AdaLN MeanFlow MLP generating 64-dim continuous latents in 1 step.
- **Audio Codec:** Causal VibeVoice 24 kHz continuous acoustic encoder & decoder (`ratios=[8, 5, 5, 4, 2, 2]`, product = 3200 samples/frame).
- **Per-session state at `max_seq=4096` (~9.1 min @ 7.5 Hz):** `128 MiB` BF16 KV cache (8 full-attention layers) + `48 MiB` FP32 GatedDeltaNet memory + `1.1 MiB` BF16 conv state = **`177.1 MiB / session`**.

## Validated Results on `trn2.3xlarge` (Single Trainium2 Chip, BF16, `max_seq=4096`)

### 1. C=1 Parity vs CPU BF16 Reference (6/6 steps, `neuron:0`)

| Metric | Measured on Trainium2 |
|---|---|
| Top-1 token agreement | **6 / 6 (100%)** |
| Hidden state cosine similarity | **0.99953 – 0.99997** |
| MeanFlow audio latent cosine similarity | **0.99934 – 0.99990** |
| VibeVoice encoder SNR | **44.0 – 53.3 dB** |
| VibeVoice decoder SNR | **27.2 – 44.1 dB** |
| C=1 steady-state step latency (1/4 cores) | **38.83 ms p50** (`29.66` LM + `4.55` enc + `4.59` dec) — **3.43x faster than real time** (vs 311 ms CPU) |

### 2. Single-Core Concurrency Scaling to KV-Cache OOM (1 LNC=2 Core, 24 GiB HBM, `max_seq=4096`)

| Concurrency `B` | LM-only p50 (ms) | Combined (LM+Codec) p50 (ms) | Combined Real-Time (`<133.3 ms`) | LM-only Tensors (GiB) | Combined Tensors (GiB) |
|---:|---:|---:|:---:|---:|---:|
| 1 | 29.04 | **38.83** | Yes | 8.71 | 9.99 |
| 2 | 34.65 | **47.45** | Yes | 8.89 | 10.17 |
| 4 | 40.04 | **62.07** | Yes | 9.24 | 10.52 |
| 8 | 49.78 | **78.55** | Yes | 9.94 | 11.23 |
| 16 | 99.60 | 148.93 | No (LM-only: Yes) | 11.35 | 12.64 |
| 24 | 131.48 | — | LM-only: Yes | 12.75 | — |
| 32 | 155.03 | 244.55 | No | 14.15 | 15.46 |
| 40 | 111.28 | — | LM-only: Yes | 15.56 | — |
| 48 | **125.72** | 260.22 | **Max 1-core LM RT** | 16.96 | 18.29 |
| 64 | 156.31 | **333.13** | No (**Max Combined**) | 19.77 | 21.12 |
| 72 | 168.72 | OOM (with 4-core) | No | 21.18 | OOM |
| 80 | **187.38** | **OOM** | No (**Max LM-only**) | 22.58 | **OOM (`status=4`)** |
| 88 | **OOM** | **OOM** | — | **KV-cache OOM (`status=4`)** | — |

### 3. Full Single Trainium2 Chip (`trn2.3xlarge`, 4 LNC=2 Cores = 96 GiB HBM, `max_seq=4096`)

| Topology | Total Concurrency `C` | Step p50 (ms) | Real-Time (`<133.3 ms`) | Throughput (frames/s) | KV + GDN State | Notes |
|---|---:|---:|:---:|---:|---:|---|
| `DP4 Combined` (`B=1`/core) | **4** | 39.44 | Yes | 102.0 | 0.69 GiB | Lowest latency full-duplex |
| `DP4 Combined` (`B=8`/core) | **32** | **78.34** | Yes | 411.4 | 5.54 GiB | Max DP4 real-time (power-of-2) |
| **`Pipe 2x LM + 2x Codec`** | **80** | **120.50** | **Yes** | **663.9** | 13.84 GiB | **Peak real-time on 1x Trn2** (`111.7 ms` LM / `120.5 ms` Codec) |
| `DP4 Combined` (`B=64`/core) | **256** | 335.56 | No | 764.7 | 44.28 GiB | **Max combined concurrency** (OOM at `C=288`) |
| `DP4 LM-only` (`B=80`/core) | **320** | 187.45 | No | 1711.9 | 55.35 GiB | **Max LM concurrency** (96.9 GiB peak HBM; KV OOM at `C=352`) |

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
