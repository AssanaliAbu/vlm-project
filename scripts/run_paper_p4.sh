#!/usr/bin/env bash
# Paper P4, P1 + P2 repeated on Gemma 4 E2B (2026-11-17; rule and procedure in notes/decisions.md,
# "P4 second model, Gemma 4 E2B", fixed before results). NEW copy of scripts/run_paper_p1.sh; only the model,
# the scripts (72 / 73), the results directory and the done marker differ. ONE pipeline per device DEV, fresh pod:
#   a: setup -> calib smoke (5 + 5) -> selftest (30 + 30 pages x 2 budgets) -> calibration (P1's 1,000 + 1,000
#      train-split questions, rebuilt and asserted equal) -> thresholds (scripts/73 --stage thresholds)
#      -> WAIT for $RES/GO (= sha256 of thresholds.json; written after thresholds.json and its decisions.md
#      line are committed) -> smoke eval (3 + 3) + smoke timing (2 + 2) -> FULL eval -> timing (300 + 300)
#   b: setup -> selftest -> WAIT for $RES/GO (thresholds.json copied in) -> smoke timing -> timing
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP
# appears meanwhile. Safety stop SAFETY s after the start, whatever happens.
# Env: SAMPLE_N (timing questions per set, drop order item 2: 150), NOREAL=1 (drop order item 1: no g50 real
#      execution), TORCH_INDEX (install torch 2.8.0 from that wheel index, old-driver hosts).
#   DEV=a GIT_COMMIT=<hash> nohup bash scripts/run_paper_p4.sh > /workspace/results_p4/logs_a/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${DEV:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p4}
MODEL=google/gemma-4-E2B-it; REV=4adf15748de9e1a0097b6274cee9c15836c41c37; L=$RES/logs_$DEV; mkdir -p "$RES" "$L" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-1200}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p4 pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-19800}
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; device $DEV; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
fail() { ts "FAILED: $1"; ts "PAPERP4 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" > "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }

# ---- setup
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
if [ -n "${TORCH_INDEX:-}" ]; then pip install -q torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_INDEX" > "$L/pip_torch.log" 2>&1 || fail "pip torch"; fi
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; nproc >> "$L/env.log"
step model_dl hf download "$MODEL" --revision "$REV" || fail "model download"
P="python scripts/72_paper_p4.py --model $MODEL --revision $REV --threads $TH --device-tag $DEV"
REAL=(); SN=${SAMPLE_N:-300}

if [ "$DEV" = "a" ]; then
    step smoke_calib $P --mode calib --n 5 --out "$RES/smoke_a/calib" || fail "smoke calib"
    step smoke_thresholds python scripts/73_paper_p4_summary.py --stage thresholds --dir "$RES/smoke_a" || fail "smoke thresholds"
fi
if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    step selftest $P --mode selftest --n "${SELFTEST_N:-30}" --out "$RES/selftest_$DEV" || fail "selftest"
fi
if [ "$DEV" = "a" ]; then
    step calib $P --mode calib --n "${CALIB_N:-1000}" --out "$RES/calib" || fail "calib"
    step thresholds python scripts/73_paper_p4_summary.py --stage thresholds --dir "$RES" || fail "thresholds"
    ts "THRESHOLDS READY: sha256 $(sha256sum "$RES/thresholds.json" | cut -d' ' -f1)"
fi
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-3600} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-3600}s"
GOSHA=$(tr -d ' \n' < "$RES/GO"); ts "GO: thresholds sha256 $GOSHA"
[ "$(sha256sum "$RES/thresholds.json" | cut -d' ' -f1)" = "$GOSHA" ] || fail "thresholds.json sha256 differs from GO"
[ "${NOREAL:-0}" = "1" ] || REAL=(--thresholds "$RES/thresholds.json" --thresholds-sha "$GOSHA")
if [ "$DEV" = "a" ]; then
    step smoke_eval $P --mode eval --n 3 --out "$RES/smoke_a/eval" || fail "smoke eval"
fi
step smoke_timing $P --mode timing --sample-n 2 --warmup 1 --reps 1 "${REAL[@]}" --out "$RES/smoke_$DEV/timing" || fail "smoke timing"
ts "SMOKE PASSED"
if [ "$DEV" = "a" ]; then
    step eval $P --mode eval --out "$RES/eval" || fail "eval"
fi
step timing $P --mode timing --sample-n "$SN" "${REAL[@]}" --out "$RES/timing_$DEV" || fail "timing"
ts "PAPERP4 DONE"
