# Merlin

**Merlin** is a public monorepo for high-performance **AWS Trainium2 / NKI** model bring-ups — spanning LLM serving, multimodal serving, RL post-training, and persistent megakernel R&D — developed by human contributors and autonomous [VibeSys](https://github.com/uw-syfi) agent teams under one shared API and evaluation harness.

## Design Philosophy: Thin Shared Shell, Self-Contained Stacks

Hardware bring-up moves fastest when model-specific NKI kernels, KV cache layouts, schedulers, and simulators are **not** prematurely abstracted across dissimilar architectures.

- **`merlin/{api,bench,runtime}/`** holds *only* genuinely model-agnostic pieces: the OpenAI-compatible serving contract (`ServingBackend`), standardized benchmark scorecards, and minimal Neuron/CPU-emulation plumbing.
- **`merlin/serving/<model>/`** and **`merlin/training/<workload>/`** are **self-contained vertical stacks**. Sibling stacks never import from one another (enforced in CI by [`scripts/check_boundaries.py`](scripts/check_boundaries.py)). Copy-and-adapt is preferred over premature cross-model coupling.
- **`.vibesys/tasks/`** holds reproducible VibeSys task contracts and evaluators at the repo root.

## Repository Map

| Path | Description | Status |
|---|---|---|
| [`merlin/api/`](merlin/api/) | Model-agnostic OpenAI/SSE schemas & `ServingBackend` protocol | Active |
| [`merlin/bench/`](merlin/bench/) | Standardized benchmark `Scorecard` schema & leaderboard generator | Active |
| [`merlin/runtime/`](merlin/runtime/) | Shared Neuron / CPU-emulation environment helpers | Active |
| [`merlin/serving/ergo/`](merlin/serving/ergo/) | **Amazon Ergo** (1.1T / 55B MoE) on `trn2.48xlarge` — FP8 KV, CP4, NKI MoE/Attn, DSPARK | Active (**489.9 tok/s/chip** C32, **35.1 tok/s** P90 C1) |
| [`merlin/serving/multimodal/`](merlin/serving/multimodal/) | Multimodal vision-encoder + projector + LLM serving bring-up | Ready for issues |
| [`merlin/serving/megakernel/`](merlin/serving/megakernel/) | Persistent / multi-layer fused NKI megakernel R&D | Ready for issues |
| [`merlin/training/rl/`](merlin/training/rl/) | RL post-training (rollouts, learner weight sync, policy updates) | Ready for issues |
| [`.vibesys/tasks/`](.vibesys/tasks/) | VibeSys device-job contracts & evaluators | Active |
| [`docs/TRN2_PITFALLS.md`](docs/TRN2_PITFALLS.md) | Shared `neuronx-cc` / Trainium2 lessons across all projects | Active |
| [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) | Validated benchmark scorecards across stacks | Active |

## Quickstart (CPU-only — no Trainium2 required)

Most Merlin issues (schedulers, KV stores, simulators, NKI simulator tests, and multi-rank CPU Gloo emulation) can be developed and tested on any Linux/macOS CPU machine:

```bash
pip install -e ".[dev,api]"

# 1. Verify package isolation boundaries
python3 scripts/check_boundaries.py

# 2. Run pure-Python shared shell tests
pytest -q merlin/api merlin/bench

# 3. Run Ergo CPU + NKI simulator tests (requires PyTorch + ergo-dev image or .[ergo] + torch)
merlin/serving/ergo/scripts/cpu-tests.sh
```

## Contributing & Parallel Issues

See [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Issues are tagged by:
- **Package:** `pkg:serving/ergo`, `pkg:serving/multimodal`, `pkg:serving/megakernel`, `pkg:training/rl`, `pkg:shared`
- **Hardware requirement:** `hw-req:cpu-only` *(anyone can pick up!)*, `hw-req:trn2-1core`, `hw-req:trn2-node`
- **Area:** `area:kernels`, `area:kv`, `area:engine`, `area:spec-decode`, `area:sim`, `area:api`

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
