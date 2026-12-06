#!/usr/bin/env bash
# CPU test runner: runs pytest inside the dev image with the repo mounted read-only (no NeuronCores are attached).
# Usage: scripts/cpu-tests.sh [pytest args...]   (default: -q merlin/serving/ergo)
# Inside a container or a vibesys job, run `python -m pytest -q -m "not device" merlin/serving/ergo` directly.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../../.." && pwd)"
image="${ERGO_IMAGE:-ergo-dev:local}"
args=("$@"); [ ${#args[@]} -eq 0 ] && args=(-q merlin/serving/ergo)
meta=()  # tokenizer / chat template / config for the service and tokenizer tests (skipped without it)
[ -d /scratch/models/ergo-meta ] && meta=(-v /scratch/models/ergo-meta:/scratch/models/ergo-meta:ro)
cmd=(docker run --rm --network none -v "$repo":/work:ro -w /work "${meta[@]}"
     -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work -e TOKENIZERS_PARALLELISM=false
     "$image" python -m pytest -p no:cacheprovider -m "not device" "${args[@]}")
if docker info >/dev/null 2>&1; then exec "${cmd[@]}"; else exec sg docker -c "$(printf '%q ' "${cmd[@]}")"; fi
