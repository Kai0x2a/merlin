# ergo-bringup — a device-job harness, NOT an optimization target

This task exists only so that Ergo device work (kernel tests, microbenchmarks, engine bring-up) can be scheduled on
the trn2.48xlarge through `vibesys-cli submit command --task ergo-bringup ...`, which arbitrates the 64 NeuronCores.
**Do not run `/vibesys:optimize ergo-bringup`, do not promote anything on it, and do not read its benchmark number as
a performance result.**

- Check: a fast smoke subset of the CPU tests passes (skeleton imports, scheduler, NKI smoke kernel in the simulator) and a trivial device
  smoke passes: a tiny NKI kernel (`x + c` over [128, 256] fp32) runs and is exact on every NeuronCore the job got
  (all 64 with `--gpus 64`).
- Benchmark: the median synced latency of that tiny kernel on one core (`smoke_kernel_ms`), only so the CLI accepts
  the task. It measures launch overhead, nothing about Ergo.
- Image: the Ergo dev image (Neuron SDK 2.33 DLC pinned by digest, nki-library 2.33, agentx-harness 1.0.13).
  The Ergo model directory is expected at `/scratch/models/ergo` (operator mount `ergo-model`).
- Real Ergo optimization tasks (AgentX C32 / C1) will be separate tasks with a protected evaluator.
