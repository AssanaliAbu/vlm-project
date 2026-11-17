#!/usr/bin/env bash
# Confidence-gated self-zoom (2026-11-17; rule in notes/decisions.md, "Confidence-gated self-zoom",
# fixed before results). ONE pipeline:
#   smoke (2 calib + 2 test questions, 2 timing pages; stops here on any error)
#   -> calibration eval (InfoVQA j % 5 == 1, DocVQA j % 10 == 1, 300 each)
#   -> gate choice (scripts/53 --stage gate -> gate.json)
#   -> WAIT for $RES/GO (written after the signal and thresholds are committed to notes/decisions.md;
#      at most GO_WAIT s, else exit)
#   -> test eval (the twoscale2 questions, with the two-band rows)
#   -> timing alone on the GPU (DocVQA first) -> summary.
# The exit trap stops the pod STOP_GRACE s after the pipeline ends (also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_gated_zoom.sh > /workspace/results_gz/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
stop_pod() {
    code=$?
    ts "gated-zoom pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
RES=${RES:-/workspace/results_gz}; L=$RES/logs; mkdir -p "$RES" "$L"
P="python scripts/52_gated_zoom.py --threads $TH"
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH; results $RES"

# ---- smoke
mkdir -p "$RES/smoke"
echo '{"signal": "maxp", "T": {"280": {"a": 0.5, "b": 0.9}, "560": {"a": 0.5, "b": 0.9}}}' > "$RES/smoke/gate_dummy.json"
$P --mode eval --split calib --n 2 --two-band --out "$RES/smoke/calib" > "$L/smoke_calib.log" 2>&1 \
 && $P --mode eval --split test --n 2 --two-band --out "$RES/smoke/test" > "$L/smoke_test.log" 2>&1 \
 && $P --mode timing --timing-n 2 --warmup 1 --reps 1 --kv --gate "$RES/smoke/gate_dummy.json" --out "$RES/smoke/timing" > "$L/smoke_timing.log" 2>&1
rc=$?; ts "smoke exit code $rc"
if [ $rc -ne 0 ]; then ts "SMOKE FAILED"; ts "GATEDZOOM DONE"; exit $rc; fi

# ---- calibration + gate choice
$P --mode eval --split calib --n "${CALIB_N:-300}" --out "$RES/calib" > "$L/calib.log" 2>&1
rc=$?; ts "calib eval exit code $rc"
[ $rc -ne 0 ] && { ts "GATEDZOOM DONE"; exit $rc; }
python scripts/53_gated_zoom_summary.py --stage gate --dir "$RES" > "$L/gate.log" 2>&1
rc=$?; ts "gate choice exit code $rc"
[ $rc -ne 0 ] && { ts "GATEDZOOM DONE"; exit $rc; }
ts "GATE READY; waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-2700} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || { ts "no GO within ${GO_WAIT:-2700}s"; ts "GATEDZOOM DONE"; exit 4; }
ts "GO: $(cat "$RES/GO")"

# ---- test split (rows), timing, summary
$P --mode eval --split test --n "${TEST_N:-500}" ${TWO_BAND---two-band} --out "$RES/test" > "$L/test.log" 2>&1
ts "test eval exit code $?"
$P --mode timing --gate "$RES/gate.json" --kv --first DocVQA --timing-n "${TIMING_N:-60}" --out "$RES/timing" > "$L/timing.log" 2>&1
ts "timing exit code $?"
python scripts/53_gated_zoom_summary.py --stage final --dir "$RES" > "$L/summary.log" 2>&1
ts "summary exit code $?"
ts "GATEDZOOM DONE"
