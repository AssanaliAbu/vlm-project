#!/usr/bin/env bash
# Prefill zoom v2 (multi-turn zoom), 2026-11-17; rule in notes/decisions.md, "Prefill zoom v2", fixed
# before results. ONE pipeline per device DEV:
#   a: selftest -> calibration (all three continuations) -> choice (scripts/57 --stage choose)
#      -> WAIT for $RES/GO (contains the variant; written after the choice is committed)
#      -> smoke -> test eval -> timing (DocVQA first) -> summary
#   b: selftest -> wait for $RES/GO (variant) -> smoke timing -> timing
# The exit trap stops the pod STOP_GRACE s after the pipeline ends (also on failure).
#   DEV=a GIT_COMMIT=<hash> nohup bash scripts/run_prefill_zoom_v2.sh > /workspace/results_pz2/logs_a/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${DEV:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
stop_pod() {
    code=$?
    ts "prefill-zoom-v2 pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
RES=${RES:-/workspace/results_pz2}; L=$RES/logs_$DEV; mkdir -p "$RES" "$L"
P="python scripts/56_prefill_zoom_v2.py --threads $TH --device-tag $DEV"
ts "code at $(pwd), commit $GIT_COMMIT; device $DEV; CPU threads $TH; results $RES"
fail() { ts "$1"; ts "PREFILLZOOM2 DONE"; exit 3; }

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    $P --mode selftest --n "${SELFTEST_N:-30}" --out "$RES/selftest_$DEV" > "$L/selftest.log" 2>&1 || fail "SELFTEST FAILED"
fi
ts "selftest passed"
if [ "$DEV" = "a" ]; then
    $P --mode eval --split calib --n "${CALIB_N:-300}" --out "$RES/calib" > "$L/calib.log" 2>&1 || fail "CALIB FAILED"
    python scripts/57_prefill_zoom_v2_summary.py --stage choose --dir "$RES" > "$L/choose.log" 2>&1 || fail "CHOICE FAILED"
    ts "CHOICE READY: $(python -c "import json; print(json.load(open('$RES/choice.json'))['choice'])")"
fi
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-2700} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-2700}s"
V=$(cat "$RES/GO"); ts "GO: variant $V"
mkdir -p "$RES/smoke_$DEV"
if [ "$DEV" = "a" ]; then
    $P --mode eval --split test --variant "$V" --n 2 --out "$RES/smoke_$DEV/test" > "$L/smoke_test.log" 2>&1 || fail "SMOKE TEST FAILED"
fi
$P --mode timing --variant "$V" --timing-n 2 --warmup 1 --reps 1 --out "$RES/smoke_$DEV/timing" > "$L/smoke_timing.log" 2>&1 || fail "SMOKE TIMING FAILED"
ts "smoke passed"
if [ "$DEV" = "a" ]; then
    $P --mode eval --split test --variant "$V" --n "${TEST_N:-500}" --out "$RES/test" > "$L/test.log" 2>&1
    ts "test eval exit code $?"
fi
$P --mode timing --variant "$V" --first DocVQA --timing-n "${TIMING_N:-60}" --out "$RES/timing_$DEV" > "$L/timing.log" 2>&1
ts "timing exit code $?"
ts "PREFILLZOOM2 DONE"
