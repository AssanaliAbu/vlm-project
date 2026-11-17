#!/usr/bin/env bash
# Single-prefill self-zoom (2026-11-17; rule in notes/decisions.md, "Single-prefill self-zoom",
# fixed before results). ONE pipeline per device DEV (a = main GPU with accuracy, b = slow GPU,
# timing only):
#   selftest (skipped if $RES/selftest_$DEV already PASSED) -> smoke -> [a: eval 500 + 500]
#   -> timing 60 + 60 pages (DocVQA first) -> [a: summary].
# The exit trap stops the pod STOP_GRACE s after the pipeline ends (also on failure).
#   DEV=a GIT_COMMIT=<hash> nohup bash scripts/run_prefill_zoom.sh > /workspace/results_pz/logs_a/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${DEV:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
stop_pod() {
    code=$?
    ts "prefill-zoom pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then   # cgroup v1 hosts
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
RES=${RES:-/workspace/results_pz}; L=$RES/logs_$DEV; mkdir -p "$RES" "$L"
P="python scripts/54_prefill_zoom.py --threads $TH --device-tag $DEV"
ts "code at $(pwd), commit $GIT_COMMIT; device $DEV; CPU threads $TH; results $RES"

if grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    ts "selftest already passed"
else
    $P --mode selftest --n "${SELFTEST_N:-30}" --out "$RES/selftest_$DEV" > "$L/selftest.log" 2>&1
    rc=$?; ts "selftest exit code $rc"
    [ $rc -ne 0 ] && { ts "SELFTEST FAILED"; ts "PREFILLZOOM DONE"; exit $rc; }
fi
mkdir -p "$RES/smoke_$DEV"
if [ "$DEV" = "a" ]; then
    $P --mode eval --n 2 --out "$RES/smoke_$DEV/eval" > "$L/smoke_eval.log" 2>&1 || { ts "SMOKE EVAL FAILED"; ts "PREFILLZOOM DONE"; exit 3; }
fi
$P --mode timing --timing-n 2 --warmup 1 --reps 1 --out "$RES/smoke_$DEV/timing" > "$L/smoke_timing.log" 2>&1 || { ts "SMOKE TIMING FAILED"; ts "PREFILLZOOM DONE"; exit 3; }
ts "smoke passed"
if [ "$DEV" = "a" ]; then
    $P --mode eval --n "${TEST_N:-500}" --out "$RES/eval" > "$L/eval.log" 2>&1
    ts "eval exit code $?"
fi
$P --mode timing --first DocVQA --timing-n "${TIMING_N:-60}" --out "$RES/timing_$DEV" > "$L/timing.log" 2>&1
ts "timing exit code $?"
if [ "$DEV" = "a" ]; then
    python scripts/55_prefill_zoom_summary.py --dir "$RES" > "$L/summary.log" 2>&1
    ts "summary exit code $?"
fi
ts "PREFILLZOOM DONE"
