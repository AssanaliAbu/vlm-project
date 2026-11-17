#!/usr/bin/env bash
# Paper P3 "more datasets" (2026-11-17; rule and procedure in notes/decisions.md, "P3 more datasets", 17:50 UTC, fixed
# before results). ONE pipeline per device DEV, from a fresh pod:
#   a: setup -> selftest (20 distinct images per set x 2 budgets) -> smoke eval (3 per set) -> smoke timing (2 per set)
#      -> WAIT for $RES/GO (written after the cost projection is committed) -> eval ChartQA -> eval TextVQA -> eval POPE
#      (all three splits, 9,000, amendment 2026-11-17 19:20 UTC; first 1,500 of EACH split only if $RES/POPE_CUT exists
#      when POPE starts: drop item 2) -> timing (300 per set)
#   RESUME=1 (device a, after the amendment): skip smoke and GO, wait until no eval process of an earlier pipeline runs,
#      then the eval steps (they resume on (ds, j)) and timing; step logs get the suffix $SFX (default _r2).
#   b: setup -> selftest -> WAIT for $RES/GO -> smoke timing -> timing
# Thresholds: P1's outputs/results/paper_p1/thresholds.json (shipped in the archive), sha256 asserted.
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP appears meanwhile.
# Safety stop SAFETY s after the start, whatever happens.
#   DEV=a GIT_COMMIT=<hash> nohup bash scripts/run_paper_p3.sh > /workspace/results_p3/logs_a/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${DEV:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p3}; L=$RES/logs_$DEV; mkdir -p "$RES" "$L" /root/local/hf_cache
THSHA=90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-1200}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p3 pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-18000}
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; device $DEV; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
fail() { ts "FAILED: $1"; ts "PAPERP3 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" > "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }
THF=outputs/results/paper_p1/thresholds.json
[ "$(sha256sum "$THF" | cut -d' ' -f1)" = "$THSHA" ] || fail "P1 thresholds.json sha256 differs"
cp "$THF" "$RES/thresholds_p1.json"; cp outputs/results/paper_p3/timing_sample.json "$RES/timing_sample.json"

# ---- setup
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
if [ -n "${TORCH_INDEX:-}" ]; then pip install -q torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_INDEX" > "$L/pip_torch.log" 2>&1 || fail "pip torch"; fi
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; nproc >> "$L/env.log"
python scripts/70_lmms_metrics.py > "$L/metric_cases.log" 2>&1 || fail "metric hand-checked cases"
step model_dl hf download google/gemma-4-E4B-it || fail "model download"
P="python scripts/70_paper_p3.py --threads $TH --device-tag $DEV"
REAL=(--thresholds "$THF" --thresholds-sha "$THSHA")

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    step selftest $P --mode selftest --n "${SELFTEST_N:-20}" --out "$RES/selftest_$DEV" || fail "selftest"
fi
SFX=""
if [ "${RESUME:-0}" = "1" ]; then
    SFX=${SFX_R:-_r2}
    ts "RESUME: waiting for running eval processes of the earlier pipeline"
    while pgrep -f "70_paper_p3.py.*--mode eval" > /dev/null; do sleep 30; done
    ts "RESUME: no eval process running"
elif [ "$DEV" = "a" ]; then
    step smoke_eval $P --mode eval --n 3 --out "$RES/smoke_a/eval" || fail "smoke eval"
    step smoke_timing $P --mode timing --sample-n 2 --warmup 1 --reps 1 "${REAL[@]}" --out "$RES/smoke_a/timing" || fail "smoke timing"
    ts "SMOKE PASSED"
fi
if [ "${RESUME:-0}" != "1" ]; then
    ts "waiting for $RES/GO"
    for _ in $(seq 1 $(( ${GO_WAIT:-3600} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
    [ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-3600}s"
    ts "GO: $(tr '\n' ' ' < "$RES/GO")"
fi
if [ "$DEV" = "b" ]; then
    step smoke_timing $P --mode timing --sample-n 2 --warmup 1 --reps 1 "${REAL[@]}" --out "$RES/smoke_b/timing" || fail "smoke timing"
    ts "SMOKE PASSED"
fi
if [ "$DEV" = "a" ]; then
    step eval_chartqa$SFX $P --mode eval --sets ChartQA --out "$RES/eval" || fail "eval ChartQA"
    step eval_textvqa$SFX $P --mode eval --sets TextVQA --out "$RES/eval" || fail "eval TextVQA"
    if [ -f "$RES/POPE_CUT" ]; then
        ts "POPE_CUT present: each POPE split cut to its first 1,500 (drop item 2)"
        step eval_pope$SFX $P --mode eval --sets POPE --n 1500 --out "$RES/eval" || fail "eval POPE"
    else
        step eval_pope$SFX $P --mode eval --sets POPE --out "$RES/eval" || fail "eval POPE"
    fi
fi
PC=(); [ -f "$RES/POPE_CUT" ] && PC=(--pope-cut)
step timing$SFX $P --mode timing --sample-n "${SAMPLE_N:-300}" "${PC[@]}" "${REAL[@]}" --out "$RES/timing_$DEV" || fail "timing"
ts "PAPERP3 DONE"
