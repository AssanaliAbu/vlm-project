#!/usr/bin/env bash
# Fovea gate 1 pipeline: accuracy (scripts/45 --mode eval), then timing alone on the GPU
# (--mode timing), then the summary (scripts/46); then stop the pod after a grace period
# (always, also on failure).
#   GIT_COMMIT=<hash> POS_RULE=mean nohup bash scripts/run_fovea.sh > /workspace/results_fovea/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${POS_RULE:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=0

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-900}s"
    sleep "${STOP_GRACE:-900}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi

source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
RES=/workspace/results_fovea/gate1; L=/workspace/results_fovea/logs; mkdir -p "$RES" "$L"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ts "code at $(pwd), commit $GIT_COMMIT, position rule $POS_RULE; results $RES"
python scripts/45_fovea_gate1.py --mode eval --out "$RES/eval" --n "${EVAL_N:-500}" --pos-rule "$POS_RULE" > "$L/eval.log" 2>&1
ts "eval exit code $?"
python scripts/45_fovea_gate1.py --mode timing --out "$RES/timing" --timing-n "${TIMING_N:-60}" --pos-rule "$POS_RULE" > "$L/timing.log" 2>&1
ts "timing exit code $?"
python scripts/46_fovea_summary.py --dir "$RES" > "$L/summary.log" 2>&1
ts "summary exit code $?"
ts "PIPELINE DONE"
