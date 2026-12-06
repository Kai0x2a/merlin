#!/usr/bin/env bash
# One device job (vibesys `ergo-bringup`, --gpus 4) with the MoE rows still to measure, sequential on one core:
#   1. EP64 prefill kernel (T 2048/8192/16384, per-item slope) + owner-side combine
#   2. expert-TP decode (moe_ep_decode at I_l 512 / 1024, allrows, T 1/8, 1-4 items, repetition slopes)
#   3. EP64 decode regression (I_l 4096, T 32, 1/4 items)
# Wall clock only (no NRT profiles).
set -x
A=${VIBESYS_ARTIFACTS_DIR:-/tmp/moe_batch}; mkdir -p "$A"
C0=$(python -c "import os;print(sorted(int(x) for x in os.environ['NEURON_RT_VISIBLE_CORES'].split(','))[0])")
export NEURON_RT_VISIBLE_CORES=$C0 NEURON_RT_ROOT_COMM_ID=127.0.0.1:47091
python -m merlin.serving.ergo.neuron.bench.bench_moe_prefill --T 2048,8192,16384 --reps 1,3 --out "$A/prefill.jsonl"
python -m merlin.serving.ergo.neuron.bench.bench_moe_ep --allrows --I 512 --reps 1,4,8 --T 1,8 --n 1,2,4 --workers 1 --out "$A/etp512.jsonl"
python -m merlin.serving.ergo.neuron.bench.bench_moe_ep --allrows --I 1024 --reps 1,4,8 --T 1,8 --n 1,2,4 --workers 1 --out "$A/etp1024.jsonl"
python -m merlin.serving.ergo.neuron.bench.bench_moe_ep --allrows --I 4096 --reps 1,4,8 --T 32 --n 1,4 --workers 1 --out "$A/ep4096.jsonl"
