# Amazon Ergo on Trainium2 (`merlin/serving/ergo`)

Self-contained serving engine, NKI kernels, FP8 KV cache + host tier, DSPARK speculative decoding, CPU reference, and tests for **Amazon Ergo** (`Amazon-FMR/Ergo`, 1.1T total / 55B active MoE, 64 layers, 48 local window-512 + 16 global layers, 256 routed experts top-8 + 1 shared) on a single `trn2.48xlarge` (16 Trainium2 chips / 64 LNC2 logical NeuronCores).

*Imported from `ergo-trn2` `origin/main` at commit `7334d4f`.*

## Current Measured Baselines (Bring-up AgentX Uncapped)

| Workload | Metric | Best Measured | Run | Key Stack |
|---|---|---:|---|---|
| **C32** (`900 s + 30 s`) | `tok/s/chip` (incl. prefix hits) | **489.9** | `j490` | FP8 KV (3,900 dev / 24,576 host), `sp_resume_min=6144`, `fe31c67` host-gap fix (6.7 ms), `block=1` |
| **C1** (`1,200 s + 600 s`) | P90 interactivity (`1000 / TPOT`) | **35.1 tok/s** *(P50 47.6)* | `j462` | `block=16`, `local_attn=fused`, `ERGO_MOE_CTILE=2`, pipelined DSPARK (`ERGO_DSPARK_AHEAD=1`, `S=4`, window 32k) |

## Layout

| Path | Responsibility |
|---|---|
| `neuron/ops/` | NKI kernels: FP8 EP decode (`moe_ep_nki.py`), prefill (`moe_prefill_nki.py`), router, CP global decode/prefill attention, local fused attention, draft ring |
| `neuron/engine/` | `NeuronOps`, CP4 global attention (`cp_attn.py`), gated KV split (`stripes.py`), FP8 KV quant (`kvquant.py`), layouts, warm-up, runner, `cp_check` |
| `dspark/` | Single-request pipelined (`drafter.py`) and batched C32 (`batch_drafter.py`) DSPARK speculative decoding + scheduler |
| `service/` | OpenAI-compatible HTTP/SSE frontend (`frontend.py`), scheduler, paged/host KV cache (`kvcache.py`), pipelined `StepLoop`, worker, CPU stub |
| `weights/` | MXFP4 → FP8 E4M3 expert converter, checkpoint loader, sharding, page-cache warming |
| `reference/` | CPU FP32/BF16 reference model, synthetic configs, golden records |
| `tests/`, `neuron/tests/`, `dspark/tests/` | CPU unit, NKI simulator, and 8/32-rank CPU Gloo emulation tests |
| `tools/`, `scripts/`, `docker/` | Offline analysis tools, CPU/AgentX runners, and `ergo-dev:local` Dockerfile |
| `docs/` | `DESIGN.md`, `INTERFACES.md`, `MODEL.md`, `KNOWN_DEAD_ENDS.md`, and `perf/*.md` |

## Running Tests (CPU-only, no Trainium required)

```bash
# Inside the ergo-dev:local Docker image (recommended; zero NeuronCores attached):
merlin/serving/ergo/scripts/cpu-tests.sh

# Or directly in a Python environment with PyTorch + test extras installed:
ERGO_CPU_SYNC_COLL=1 pytest -q -m "not device" merlin/serving/ergo
```

## Serving

```bash
# CPU stub server (no device):
python -m merlin.serving.ergo.service --profile STUB --host 127.0.0.1 --port 8000

# Trainium2 C32 / C1 profiles (inside container with model shards mounted):
python -m merlin.serving.ergo.service --profile C32 --host 0.0.0.0 --port 8000
python -m merlin.serving.ergo.service --profile C1  --host 0.0.0.0 --port 8000
```

## Open High-Impact Workstreams (good starting points for Issues)

1. **C32 prefill throughput (currently 1.65–1.9k tok/s busy — ~75–85% bottleneck once batched DSPARK lands):** NKI local prefill for larger chunks, multi-layer prefill fusion, and higher effective SP packing.
2. **Multi-row decode block regions (`block=16` / shifted `layer_region=2`):** Minimal `neuronx-cc` collective buffer-clobbering repro for the Neuron toolchain team + shifted `[MoE k + attn k+1]` region path (~40% C32 decode speedup).
3. **Contiguous block host-KV store (`kvcache.py` + `neuron_ops.py`):** Replace per-page host assembly (which regressed `j496`) so deep 1-hour C32 sessions don't stall on 4–6 s spill/fill bursts.
4. **DSPARK `S=7–8` verify + confidence-head adaptive `N`:** Designed in `docs/perf/dspark.md` §11; lifts C1 past 35 tok/s P90 once multi-row decode regions are unblocked.

Before picking up a performance issue, check [`docs/KNOWN_DEAD_ENDS.md`](docs/KNOWN_DEAD_ENDS.md) so you don't repeat already-ruled-out ideas.
