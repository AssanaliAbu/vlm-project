#!/usr/bin/env bash
# Vision-encoder early exit with a small trained adapter (2026-11-17; rule in notes/decisions.md,
# "Vision-encoder early exit", fixed before results). ONE pipeline, from a fresh pod:
#   setup (venv; model download, then selftest, in parallel with the training-data build)
#   -> smoke (train 20 steps, calib 2+2 questions, kl 16 rows, eval 2+2, timing 1+1 pages, summary)
#   -> train (feature regression, all adapters) -> calib (best k for the KL arm)
#   -> kl (time-boxed; failure does not stop the pipeline) -> eval 500 + 500 -> timing 60 + 60
#   (DocVQA first, alone on the GPU) -> summary.
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure (unless
# $RES/NOSTOP appears meanwhile). Safety stop SAFETY s after the start, whatever happens.
#   GIT_COMMIT=<hash> nohup bash scripts/run_encoder_exit.sh > /workspace/results_ee/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_ee}; L=$RES/logs; DATA=${DATA:-/root/local/data_ee}; mkdir -p "$RES" "$L" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-1200}; else grace=${STOP_GRACE:-300}; fi
    ts "encoder-exit pipeline exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
( podenv; sleep "${SAFETY:-13500}"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT; CPU threads $TH; results $RES; data $DATA; safety stop in ${SAFETY:-13500}s"
fail() { ts "FAILED: $1"; ts "ENCEXIT DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" > "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }

# ---- setup
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
P="python scripts/56_encoder_exit.py --threads $TH --data $DATA"
if [ ! -f "$DATA/dedup_report.json" ]; then step data python scripts/56_encoder_exit.py --mode data --data "$DATA" --out "$RES/data" & DPID=$!; else DPID=; fi
step model_dl hf download google/gemma-4-E4B-it || fail "model download"
step selftest $P --mode selftest --n 3 --out "$RES/selftest" || fail "selftest"
if [ -n "$DPID" ]; then wait "$DPID" || fail "data build"; fi
[ -f "$DATA/dedup_report.json" ] || fail "no training data"

# ---- smoke
SM=$RES/smoke; CKS=$SM/train/ckpt/adapters_final.pt
step smoke_train $P --mode train --n-train 40 --held-n 4 --max-steps 20 --warmup 5 --workers 2 --out "$SM/train" || fail "smoke train"
step smoke_calib $P --mode calib --n 2 --calib-timing-n 1 --ckpt "$CKS" --out "$SM/calib" || fail "smoke calib"
step smoke_kl $P --mode kl --kl-n 16 --kl-accum 4 --kl-minutes 3 --best-k "$SM/calib/best_k.json" --ckpt "$CKS" --out "$SM/kl" || fail "smoke kl"
step smoke_eval $P --mode eval --n 2 --ckpt "$CKS" --kl-ckpt "$SM/kl/ckpt/kl_adapter.pt" --out "$SM/eval" || fail "smoke eval"
step smoke_timing $P --mode timing --timing-n 1 --warmup-pages 1 --reps 1 --ckpt "$CKS" --kl-ckpt "$SM/kl/ckpt/kl_adapter.pt" --out "$SM/timing" || fail "smoke timing"
step smoke_summary python scripts/57_encoder_exit_summary.py --dir "$SM" || fail "smoke summary"
ts "SMOKE PASSED"

# ---- full run
CK=$RES/train/ckpt/adapters_final.pt; KLC=$RES/kl/ckpt/kl_adapter.pt
step train $P --mode train --epochs "${EPOCHS:-3}" --out "$RES/train" || fail "train"
step calib $P --mode calib --n "${CALIB_N:-100}" --ckpt "$CK" --out "$RES/calib" || fail "calib"
step kl $P --mode kl --kl-n "${KL_N:-1000}" --kl-minutes "${KL_MIN:-25}" --best-k "$RES/calib/best_k.json" --ckpt "$CK" --out "$RES/kl" || ts "KL arm failed: continuing without it"
step eval $P --mode eval --n "${TEST_N:-500}" --ckpt "$CK" --kl-ckpt "$KLC" --out "$RES/eval" || fail "eval"
step timing $P --mode timing --first DocVQA --timing-n "${TIMING_N:-60}" --ckpt "$CK" --kl-ckpt "$KLC" --out "$RES/timing" || fail "timing"
step summary python scripts/57_encoder_exit_summary.py --dir "$RES" || fail "summary"
ts "ENCEXIT DONE"
