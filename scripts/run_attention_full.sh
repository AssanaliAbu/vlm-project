#!/usr/bin/env bash
# Full-validation run of the attention selector, then summary, then stop the pod after a grace
# period (always, also on failure). Settings come from the G2 calibration, via the environment:
#   GIT_COMMIT=<hash> KIND=relgen LAYERS="29" SELECT=band3 PLACE=before NAME=attn-relgen29-band3-before \
#     nohup bash scripts/run_attention_full.sh > /workspace/attn_full_pipeline.log 2>&1 < /dev/null &
set -euo pipefail
: "${GIT_COMMIT:?}" "${KIND:?}" "${LAYERS:?}" "${SELECT:?}" "${NAME:?}"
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
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT; kind=$KIND layers=$LAYERS select=$SELECT place=${PLACE:-before} name=$NAME"
# shellcheck disable=SC2086
python scripts/22_attention_full_eval.py --kind "$KIND" --layers $LAYERS --select "$SELECT" --place "${PLACE:-before}" --name "$NAME" \
    --out "$OUT" ${EXTRA_ARGS:-} > "/workspace/logs_attn/full_$NAME.log" 2>&1
echo "[$(date -u +%FT%TZ)] full eval done"
python scripts/23_summarize_full.py --dir "$OUT" > /workspace/logs_attn/full_summary.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
