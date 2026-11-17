#!/usr/bin/env bash
# Two-scale control, crop-first re-run (2026-11-17; rule in notes/decisions.md, "Two-scale control,
# crop-first re-run"). ONE pipeline, no hand-over between drivers: self-test (crop-first band vs
# the old band; stops here if answers differ on more than 3 of 20) -> evaluation (8 settings with
# the crop-first band + the 2 page-attention selector rows) -> timing alone on the GPU (DocVQA
# first; stock 280 / 560 / 1120, the 8 crop-first settings, the 4 oracle settings with the old
# band path) -> summary. Then it stops the pod after a grace period (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_twoscale2.sh > /workspace/results_fovea/twoscale2/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
stop_pod() {
    code=$?
    ts "twoscale2 pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
# CPU threads = the container's CPU quota (torch otherwise starts one thread per visible core, e.g. 128 on a 27-CPU
# quota, which made the processor 2-10x slower on this pod type); applies to every setting alike.
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
RES=/workspace/results_fovea/twoscale2; L=$RES/logs; G1=/workspace/results_fovea/gate1; mkdir -p "$RES" "$L"
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH; results $RES; gate 1 rows $(wc -l < "$G1/eval/preds.jsonl")"
python scripts/50_twoscale.py --mode selftest --threads "$TH" --band-path crop --out "$RES/selftest" --gate1 "$G1" --selftest-n "${SELFTEST_N:-20}" > "$L/selftest.log" 2>&1
rc=$?
ts "selftest exit code $rc"
if [ $rc -ne 0 ]; then ts "SELFTEST FAILED: eval and timing not run"; ts "TWOSCALE2 DONE"; exit $rc; fi
python scripts/50_twoscale.py --mode eval --threads "$TH" --band-path crop --page-selector --no-u16 --out "$RES/eval" --gate1 "$G1" --n "${EVAL_N:-500}" > "$L/eval.log" 2>&1
ts "eval exit code $?"
python scripts/50_twoscale.py --mode timing --threads "$TH" --band-path crop --timing-full-oracle --first DocVQA --out "$RES/timing" --gate1 "$G1" --timing-n "${TIMING_N:-60}" > "$L/timing.log" 2>&1
ts "timing exit code $?"
python scripts/51_twoscale_summary.py --dir "$RES" --rule v2 --timing-n "${TIMING_N:-60}" > "$L/summary.log" 2>&1
ts "summary exit code $?"
ts "TWOSCALE2 DONE"
