# Multimodal Serving (`merlin/serving/multimodal`)

Self-contained workspace for multimodal model bring-ups (vision encoder, multimodal projector, image-token KV management, and LLM serving) on Trainium2.

## Planned Structure

```text
merlin/serving/multimodal/
├── kernels/      # NKI vision attention / patchify / projector kernels
├── engine/       # NeuronOps, graph warm-up, multi-chip layout
├── kv/           # Vision + text paged KV cache and prefix caching
├── sim/          # Roofline & serving simulator plugin
├── bench/        # Microbenches + bench/results/*.json scorecards
├── tests/        # CPU parity & NKI simulator tests
└── docs/         # ARCHITECTURE.md, INTERFACES.md, KNOWN_DEAD_ENDS.md
```

## Rules
- Implement `merlin.api.ServingBackend` (or serve via `merlin.api` OpenAI multimodal schemas).
- Do not import from sibling packages (`merlin.serving.ergo`, `merlin.training.*`); copy-and-adapt kernels/KV primitives locally instead.
- Place VibeSys task contracts at `.vibesys/tasks/mm-*`.
