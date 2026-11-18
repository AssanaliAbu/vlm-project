#!/usr/bin/env bash
# Paper P7 "look and think" (zoom + thinking mode on; rule in notes/decisions.md, entry "2026-11-18: budget rule changed by
# the user; P7 'look and think' rule written before any row"). THINKING MODE ON for the new rows (user decision, P7 only).
# ONE pipeline on one pod, resume-safe (re-run with the same command after a container restart):
#   setup -> selftest (gates vs P1 / P0; stop if the hard gates fail) -> smoke (first 64 questions, the three rows)
#   -> WAIT for $RES/GO (written after the cost projection is in notes/budget.md and committed; the file is sourced and
#      may set ROWS="zt_p1120 zt_p560" (drop t560), BS=<n> and BS1120=<n> (batch of the page-1120 zoom row))
#   -> eval (full InfographicVQA validation, sorted batches, append-only) -> summary (scripts/83) -> PAPERP7 DONE
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP appears.
# Safety stop SAFETY s after the (re)start, whatever happens.
#   GIT_COMMIT=<hash> nohup bash scripts/run_paper_p7.sh > /workspace/results_p7/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p7}; L=$RES/logs; mkdir -p "$RES" "$L" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-900}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p7 pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-45000}          # 12.5 h at $0.72/hr = $9 (the stop-and-report projection limit)
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
ts "THINKING MODE ON for zt_p1120 / zt_p560 / t560 by the user's decision for P7 only (hard rule 5 waived for this run)"
fail() { ts "FAILED: $1"; ts "PAPERP7 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" >> "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }

# ---- setup (idempotent)
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee -a "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; nproc >> "$L/env.log"
sha256sum "$(python -c 'import transformers.models.gemma4.modeling_gemma4 as m; print(m.__file__)')" >> "$L/env.log"
step model_dl hf download google/gemma-4-E4B-it || fail "model download"
P="python scripts/82_paper_p7.py --threads $TH"

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    step selftest $P --mode selftest --bs 50 --out "$RES/selftest" || fail "selftest gates (see $L/selftest.log)"
fi
if ! grep -q "^DONE" "$L/smoke.log" 2>/dev/null; then
    step smoke $P --mode smoke --n 64 --bs 64 --out "$RES/smoke" || fail "smoke (see $L/smoke.log)"
fi
ts "SMOKE PASSED"
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-3600} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-3600}s"
ROWS="zt_p1120 zt_p560 t560"; BS=64; BS1120=32
source "$RES/GO"
ts "GO: ROWS='$ROWS' BS=$BS BS1120=$BS1120"
if ! grep -q "^DONE" "$L/eval.log" 2>/dev/null; then
    # shellcheck disable=SC2086
    step eval $P --mode eval --rows $ROWS --bs "$BS" --bs-1120 "$BS1120" --out "$RES/eval" || fail "eval"
fi
step summary python scripts/83_paper_p7_summary.py --dir "$RES" || fail "summary"
ts "PAPERP7 DONE"
