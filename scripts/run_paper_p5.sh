#!/usr/bin/env bash
# Paper P5, ablation table (2026-11-17; procedure in notes/decisions.md, "P5 ablation table" and the P5 implementation
# entry, fixed before results; re-run scope of the 19:40 UTC entry: SCOPE=trimmed, 100 + 100 timing questions). ONE pipeline on device a:
#   setup -> selftest (10 + 10 pages x 2 budgets) -> smoke eval (5 + 5 questions, all rows) -> smoke timing
#   (2 + 2 questions, all settings, 1 warm-up, 1 rep) -> smoke summary (P1 reproduction, seconds per row)
#   -> WAIT for $RES/GO (written after the cost projection is in notes/budget.md and committed; the file is sourced
#   and may set DROP=<row prefixes> and SETTINGS=<timing settings> for the pre-registered drop order)
#   -> eval (500 + 500) -> timing (150 + 150, P2 protocol) -> summary (scripts/75 --stage final) -> PAPERP5 DONE
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP appears.
# Safety stop SAFETY s after the start, whatever happens.
#   GIT_COMMIT=<hash> nohup bash scripts/run_paper_p5.sh > /workspace/results_p5/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p5}; L=$RES/logs; mkdir -p "$RES" "$L" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-1200}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p5 pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-15800}          # re-run (2026-11-17 19:40 UTC scope): 4.39 h at $0.72/hr ≈ $3.16 < the $3.3 cap
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
fail() { ts "FAILED: $1"; ts "PAPERP5 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" > "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }

# ---- setup
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; nproc >> "$L/env.log"
sha256sum "$(python -c 'import transformers.models.gemma4.modeling_gemma4 as m; print(m.__file__)')" >> "$L/env.log"
step model_dl hf download google/gemma-4-E4B-it || fail "model download"
P="python scripts/74_paper_p5.py --threads $TH --device-tag a --scope ${SCOPE:-trimmed}"

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    step selftest $P --mode selftest --n "${SELFTEST_N:-10}" --out "$RES/selftest_a" || fail "selftest"
fi
if [ ! -f "$RES/smoke/smoke_summary.json" ]; then
    step smoke_eval $P --mode eval --n 5 --out "$RES/smoke/eval" || fail "smoke eval"
    step smoke_timing $P --mode timing --sample-n 2 --warmup 1 --reps 1 --out "$RES/smoke/timing" || fail "smoke timing"
    step smoke_summary python scripts/75_paper_p5_summary.py --stage smoke --dir "$RES" || fail "smoke summary"
fi
python -c "import json, sys; sys.exit(0 if json.load(open('$RES/smoke/smoke_summary.json'))['reproduction']['exact'] else 1)" \
    || [ "${ALLOW_REPRO_DIFF:-0}" = "1" ] || fail "smoke method rows differ from P1 (set ALLOW_REPRO_DIFF=1 only after inspection)"
ts "SMOKE PASSED"
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-3600} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-3600}s"
DROP=""; SETTINGS=""
source "$RES/GO"
ts "GO: DROP='$DROP' SETTINGS='$SETTINGS'"
step eval $P --mode eval ${DROP:+--drop "$DROP"} --out "$RES/eval" || fail "eval"
step timing $P --mode timing --sample-n "${SAMPLE_N:-100}" ${SETTINGS:+--settings "$SETTINGS"} --out "$RES/timing_a" || fail "timing"
step summary python scripts/75_paper_p5_summary.py --stage final --dir "$RES" || fail "summary"
ts "PAPERP5 DONE"
