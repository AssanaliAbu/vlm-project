#!/usr/bin/env bash
# Un-pooling (scripts/48 + 49), queued behind fovea gate 1 on the same pod (2026-11-16).
# Waits until gate 1's pipeline log says PIPELINE DONE, then SIGKILLs that pipeline's shell (it is
# only sleeping in its stop-grace trap; SIGKILL skips the trap, so the pod is not stopped), runs the
# self-test, the evaluation, the timing (alone on the GPU) and the summary, then stops the pod after
# a grace period (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_unpool.sh > /workspace/results_fovea/logs/unpool_pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
G1=/workspace/results_fovea/logs/pipeline.log
ts "waiting for gate 1 ($G1)"
until grep -q "PIPELINE DONE" "$G1" 2>/dev/null; do sleep 10; done
P=$(pgrep -f "bash scripts/run_fovea[.]sh" || true)
ts "gate 1 done; its shell pid(s): ${P:-none}"
[ -n "$P" ] && kill -9 $P
sleep 2; pgrep -af "run_fovea[.]sh" || ts "gate 1 shell gone (its stop is cancelled; this pipeline stops the pod)"

stop_pod() {
    code=$?
    ts "unpool pipeline exit code $code; stopping pod in ${STOP_GRACE:-600}s"
    sleep "${STOP_GRACE:-600}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
RES=/workspace/results_fovea/unpool; L=/workspace/results_fovea/logs; mkdir -p "$RES" "$L"
ts "code at $(pwd), commit $GIT_COMMIT; results $RES"
python scripts/48_unpool.py --mode selftest --n 5 --out "$RES/selftest" > "$L/unpool_selftest.log" 2>&1
ts "selftest exit code $?"
python scripts/48_unpool.py --mode eval --out "$RES/eval" --n "${EVAL_N:-500}" > "$L/unpool_eval.log" 2>&1
ts "eval exit code $?"
python scripts/48_unpool.py --mode timing --out "$RES/timing" --timing-n "${TIMING_N:-60}" > "$L/unpool_timing.log" 2>&1
ts "timing exit code $?"
python scripts/49_unpool_summary.py --dir "$RES" > "$L/unpool_summary.log" 2>&1
ts "summary exit code $?"
ts "UNPOOL DONE"
