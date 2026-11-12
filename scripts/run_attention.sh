#!/usr/bin/env bash
# G2 attention-selector test: test -> summary, then stop the pod after a grace period (always,
# also on failure). The grace is 30 minutes by default so a follow-up run can reuse the pod
# (user, 2026-11-12: "don't stop the running pod if it's still running"). To keep the pod, kill
# this script with `kill -9` before the grace ends; to stop sooner, set STOP_GRACE.
#   GIT_COMMIT=<hash> nohup bash scripts/run_attention.sh > /workspace/attn_pipeline.log 2>&1 < /dev/null &
set -euo pipefail
: "${GIT_COMMIT:?set GIT_COMMIT to the checked-out commit}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-1800}s"
    sleep "${STOP_GRACE:-1800}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
OUT=/workspace/results/attn_selector
mkdir -p /workspace/logs_attn
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT"
python scripts/20_attention_selector.py --locs outputs/answer_locs/val_locs.jsonl --out "$OUT" \
    > /workspace/logs_attn/attention_selector.log 2>&1
echo "[$(date -u +%FT%TZ)] test done"
python scripts/21_summarize_attention.py --dir "$OUT" > /workspace/logs_attn/summary.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
