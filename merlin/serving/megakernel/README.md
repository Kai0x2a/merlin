# Megakernel (`merlin/serving/megakernel`)

Self-contained workspace for persistent and multi-layer fused NKI megakernel decode/prefill prototypes on Trainium2.

## Planned Structure

```text
merlin/serving/megakernel/
├── kernels/      # Persistent NKI kernels & on-chip sync primitives
├── engine/       # Host launcher, weight packing, collective wiring
├── sim/          # DMA / PE / collective overlap simulator
├── bench/        # Microbenches + bench/results/*.json scorecards
├── tests/        # NKI simulator & CPU reference parity tests
└── docs/         # ARCHITECTURE.md, INTERFACES.md, KNOWN_DEAD_ENDS.md
```

## Rules
- Keep prototypes fully self-contained here (zero imports from `merlin.serving.ergo` or other siblings).
- Place VibeSys task contracts at `.vibesys/tasks/megakernel-*`.
