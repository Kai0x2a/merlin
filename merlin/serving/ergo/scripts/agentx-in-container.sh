#!/bin/bash
# The real AgentX harness (agentx-harness 1.0.13, offline corpus) against the Ergo service, inside ergo-dev:local.
# Usage (host): scripts/agentx-stub.sh [harness args...]   env: PROFILE (STUB), C (4), N (8), DUR (60), TMO, PRE/DEC (stub ms)
# A duration < 900 s needs --unsafe-override (the harness then marks the run submission_valid=false): a shape check.
set -u
cd /work
export PYTHONPATH=/work ERGO_STUB_PREFILL_MS=${PRE:-5} ERGO_STUB_DECODE_MS=${DEC:-5}
python -m merlin.serving.ergo.service --profile ${PROFILE:-STUB} --port 8000 --log-dir /out/svc > /out/service.log 2>&1 &
SVC=$!
for i in $(seq 120); do curl -sf localhost:8000/health >/dev/null && break; sleep 1; done
export HF_HOME=/opt/agentx/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 AIPERF_DATASET_MMAP_CACHE_DIR=/tmp/mmap
timeout ${TMO:-600} /opt/agentx/venv/bin/agentx profile --url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model Amazon-FMR/Ergo --tokenizer /scratch/models/ergo-meta --concurrency ${C:-4} \
  --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42 --num-dataset-entries ${N:-8} \
  --benchmark-duration ${DUR:-60} --benchmark-grace-period 10 --output-artifact-dir /out/agentx --ui-type simple "$@" > /out/client.log 2>&1
echo "harness exit $?" >> /out/client.log
curl -s localhost:8000/state > /out/state.json
kill -TERM $SVC; wait $SVC; echo "service exit $?" >> /out/client.log
