# RL Post-Training (`merlin/training/rl`)

Self-contained workspace for RL post-training experiments on Trainium2 (GRPO/PPO policy updates, rollout generation, rollout↔learner weight synchronization, and reward verification).

## Planned Structure

```text
merlin/training/rl/
├── kernels/      # NKI training / loss / fused log-prob kernels
├── rollout/      # Rollout runner & weight-sync client (may talk to serving engines over `merlin.api`)
├── trainer/      # Policy optimization loop, checkpointing, distributed collectives
├── sim/          # Step-time & rollout/learner overlap simulator
├── bench/        # Throughput benchmarks + bench/results/*.json scorecards
├── tests/        # CPU reference & numerical parity tests
└── docs/         # ARCHITECTURE.md, INTERFACES.md, KNOWN_DEAD_ENDS.md
```

## Rules
- Do not import internals from `merlin.serving.*`; interact with serving stacks strictly through `merlin.api` (HTTP or protocol) or copy-and-adapt locally.
- Place VibeSys task contracts at `.vibesys/tasks/rl-*`.
