#!/usr/bin/env bash
# Latency gate: scripts/28 (self-tests + timing), then the summary, then stop the pod after a
# grace period (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_latency.sh > /workspace/latency_pipeline.log 2>&1 < /dev/null &
# Smoke test first: EXTRA_ARGS="--n 4 --selftest 2 --warmup 1 --reps 1" OUT=/workspace/results/latency_smoke STOP_GRACE=...
set -euo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-1800}s"
    sleep "${STOP_GRACE:-1800}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
OUT=${OUT:-/workspace/results/latency_two_pass}
mkdir -p /workspace/logs_latency "$OUT"
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT; out $OUT; extra args: ${EXTRA_ARGS:-none}"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
# shellcheck disable=SC2086
python scripts/28_latency_two_pass.py --out "$OUT" ${EXTRA_ARGS:-} > "/workspace/logs_latency/$(basename "$OUT").log" 2>&1
echo "[$(date -u +%FT%TZ)] timing done"
python scripts/29_summarize_latency.py --dir "$OUT" > "/workspace/logs_latency/$(basename "$OUT")_summary.log" 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
