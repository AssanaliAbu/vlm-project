#!/usr/bin/env bash
# one-off: resume P0 stage 2 after the container restart of ~20:35-20:39 UTC; same code (f09bc1c) and settings; then stop the pod
set -uo pipefail
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT=f09bc1c PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
RES=/workspace/results_p0t; L=$RES/logs
stop_pod() {
    ts "resume driver exit; stopping pod in ${STOP_GRACE:-120}s" >> $L/pipeline.log
    sleep "${STOP_GRACE:-120}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT
source /root/local/venv/bin/activate
cd /root/code/f09bc1c
ts "stage 2 resumed after container restart (commit $GIT_COMMIT)" >> $L/pipeline.log
python scripts/60_thinking_check.py --mode eval --out "$RES/eval" --sets InfographicVQA --full --modes t > "$L/eval2b.log" 2>&1
ts "stage 2 (resumed) eval exit code $?" >> $L/pipeline.log
ts "P0THINK DONE" >> $L/pipeline.log
