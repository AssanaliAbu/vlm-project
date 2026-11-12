#!/usr/bin/env bash
# Full-validation run of the attention selector, then summary, then stop the pod after a grace
# period (always, also on failure). Settings come from the G2 / G2b calibration via SPECS (one
# --spec string per setting, separated by spaces):
#   GIT_COMMIT=<hash> SPECS="name=...,kind=gen,layers=29,select=band3,place=before name=..." \
#     nohup bash scripts/run_attention_full.sh > /workspace/attn_full_pipeline.log 2>&1 < /dev/null &
set -euo pipefail
: "${GIT_COMMIT:?}" "${SPECS:?}"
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
OUT=/workspace/results/attn_full
mkdir -p /workspace/logs_attn
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT; specs: $SPECS"
SPEC_ARGS=""
for sp in $SPECS; do SPEC_ARGS="$SPEC_ARGS --spec $sp"; done
# shellcheck disable=SC2086
python scripts/22_attention_full_eval.py $SPEC_ARGS --out "$OUT" ${EXTRA_ARGS:-} > /workspace/logs_attn/full_eval.log 2>&1
echo "[$(date -u +%FT%TZ)] full eval done"
python scripts/23_summarize_full.py --dir "$OUT" > /workspace/logs_attn/full_summary.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
