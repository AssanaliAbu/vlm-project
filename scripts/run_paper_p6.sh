#!/usr/bin/env bash
# Paper P6, hidden-test submission files (2026-11-18; rule in notes/decisions.md, the P6 entries of 2026-11-18, the
# amended one binding). ONE pipeline on one pod, resume-safe (re-run with the same command after a container restart):
#   setup -> ids (test id-set checks; stop if they fail) -> smoke (first 50 + 50 validation questions = P1's stored
#   rows; stop if the gate fails) -> smoke timing (2 + 2 test questions, only on P1's card type)
#   -> WAIT for $RES/GO (written after the cost projection is in notes/budget.md and committed; the file is sourced and
#   may set NOTIMING=1 (drop order item 1) and NO280=1 (drop order item 2))
#   -> eval (full test splits) -> timing (300 + 300 test questions, P1's protocol, only on P1's card type)
#   -> summary + submit files (scripts/77 --stage final) -> PAPERP6 DONE
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP appears.
# Safety stop SAFETY s after the (re)start, whatever happens.
#   GIT_COMMIT=<hash> nohup bash scripts/run_paper_p6.sh > /workspace/results_p6/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p6}; L=$RES/logs; mkdir -p "$RES" "$L" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-900}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p6 pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-13800}          # 3.83 h at $0.72/hr ≈ $2.76 (task cap $3)
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
fail() { ts "FAILED: $1"; ts "PAPERP6 DONE"; exit 2; }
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
GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
SE=0; [ "$GPU" = "NVIDIA RTX PRO 4500 Blackwell Server Edition" ] && SE=1
ts "GPU '$GPU'; P1 card type (test timing allowed): $SE"
P="python scripts/76_paper_p6_test.py --threads $TH --device-tag a"

if ! grep -q "IDS PASSED" "$L/ids.log" 2>/dev/null; then
    step ids $P --mode ids --out "$RES/ids" || fail "test id checks (see $L/ids.log)"
fi
if ! grep -q "SMOKE GATE PASSED" "$L/smoke.log" 2>/dev/null; then
    step smoke $P --mode smoke --n 50 --out "$RES/smoke" || fail "smoke gate against P1 (see $L/smoke.log)"
fi
if [ "$SE" = "1" ] && ! grep -q "^DONE" "$L/smoke_timing.log" 2>/dev/null; then
    step smoke_timing $P --mode timing --ids "$RES/ids/test_ids.json" --sample-n 2 --warmup 1 --reps 1 --real --out "$RES/smoke/timing" || fail "smoke timing"
fi
ts "SMOKE PASSED"
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-3600} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-3600}s"
NOTIMING=0; NO280=0
source "$RES/GO"
ts "GO: NOTIMING=$NOTIMING NO280=$NO280"
X=(); [ "$NO280" = "1" ] && X=(--no280)
if ! grep -q "^DONE" "$L/eval.log" 2>/dev/null; then
    step eval $P --mode eval "${X[@]}" --ids "$RES/ids/test_ids.json" --out "$RES/eval" || fail "eval"
fi
if [ "$SE" = "1" ] && [ "$NOTIMING" != "1" ]; then
    if ! grep -q "^DONE" "$L/timing.log" 2>/dev/null; then
        step timing $P --mode timing "${X[@]}" --ids "$RES/ids/test_ids.json" --real --out "$RES/timing_a" || fail "timing"
    fi
else
    ts "no test timing (P1 card type: $SE, NOTIMING=$NOTIMING): the summary composes time from P1's device-a rows"
fi
step summary python scripts/77_paper_p6_summary.py --stage final --dir "$RES" || fail "summary"
ts "PAPERP6 DONE"
