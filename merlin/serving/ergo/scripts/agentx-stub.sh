#!/usr/bin/env bash
# Run the AgentX harness against the service on the CPU stub (no device) and keep the evidence in logs/agentx-stub.
# Example: scripts/agentx-stub.sh --unsafe-override      (60 s, C 4; outputs: logs/agentx-stub/{client,service}.log)
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../../.." && pwd)"
out="$repo/logs/agentx-stub"; mkdir -p "$out"; chmod 777 "$out"
sg docker -c "docker run --rm --network none -v $repo:/work:ro -v /scratch/models/ergo-meta:/scratch/models/ergo-meta:ro \
  -v $repo/merlin/serving/ergo/scripts/agentx-in-container.sh:/run.sh:ro -v $out:/out -e PROFILE=${PROFILE:-STUB} -e C=${C:-4} -e N=${N:-8} \
  -e DUR=${DUR:-60} -e TMO=${TMO:-900} ergo-dev:local bash /run.sh $*"
tail -3 "$out/client.log"
