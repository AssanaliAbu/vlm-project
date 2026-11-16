#!/usr/bin/env bash
# Two-scale control (scripts/50 + 51), queued behind the un-pooling run on the same pod (2026-11-16).
# Waits for UNPOOL DONE, SIGKILLs the un-pooling driver's shell (only sleeping in its stop-grace
# trap; SIGKILL skips the trap), runs the evaluation, the timing (alone on the GPU) and the
# summary, then stops the pod after a grace period (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_twoscale.sh > /workspace/results_fovea/logs/twoscale_pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
U=/workspace/results_fovea/logs/unpool_pipeline.log
ts "waiting for the un-pooling run ($U)"
until grep -q "UNPOOL DONE" "$U" 2>/dev/null; do sleep 10; done
P=$(pgrep -f "bash scripts/run_unpool[.]sh" || true)
ts "un-pooling done; its shell pid(s): ${P:-none}"
[ -n "$P" ] && kill -9 $P
sleep 2; pgrep -af "run_unpool[.]sh" || ts "un-pooling shell gone (its stop is cancelled; this pipeline stops the pod)"

stop_pod() {
    code=$?
    ts "two-scale pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
RES=/workspace/results_fovea/twoscale; L=/workspace/results_fovea/logs; G1=/workspace/results_fovea/gate1; mkdir -p "$RES" "$L"
ts "code at $(pwd), commit $GIT_COMMIT; results $RES; fractions ${FRACS:-0.25 0.5}"
# shellcheck disable=SC2086
python scripts/50_twoscale.py --mode eval --out "$RES/eval" --gate1 "$G1" --n "${EVAL_N:-500}" --fracs ${FRACS:-0.25 0.5} > "$L/twoscale_eval.log" 2>&1
ts "eval exit code $?"
# shellcheck disable=SC2086
python scripts/50_twoscale.py --mode timing --out "$RES/timing" --gate1 "$G1" --timing-n "${TIMING_N:-60}" --fracs ${FRACS:-0.25 0.5} > "$L/twoscale_timing.log" 2>&1
ts "timing exit code $?"
python scripts/51_twoscale_summary.py --dir "$RES" > "$L/twoscale_summary.log" 2>&1
ts "summary exit code $?"
ts "TWOSCALE DONE"
