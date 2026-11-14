#!/usr/bin/env bash
# Strict timing (scripts/38, alone on the GPU), then the refiners (scripts/36 train, scripts/37
# eval) at the 140 rung and, if RUNG280=1, at the 280 rung; then stop the pod after a grace period
# (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_refiner.sh > /workspace/refiner_pipeline.log 2>&1 < /dev/null &
# Smoke test: SMOKE=1 NO_STOP=1 bash scripts/run_refiner.sh
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-1200}s"
    sleep "${STOP_GRACE:-1200}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
ARMS="mlp:0 mlp:1 mlp:2 conv:0 conv:1 conv:2 attn:0 attn:1 attn:2 mlp:0:-infographic_vqa mlp:0:-docvqa"
if [ "${SMOKE:-0}" = "1" ]; then
    RES=/workspace/results_smoke; CK=/workspace/ckpt_smoke; TN=6; ST=3; MS=${SMOKE_SAMPLES:-48}; EN=12
else
    RES=/workspace/results; CK=/workspace/ckpt_refiner; TN=120; ST=10; MS=4000; EN=2000
fi
L=$RES/logs; mkdir -p "$L"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ts "code at $(pwd), commit $GIT_COMMIT; results $RES"

if [ "${SKIP_TIMING:-0}" != "1" ]; then
    python scripts/38_strict_timing.py --out "$RES/strict_timing" --n "$TN" --selftest "$ST" > "$L/timing.log" 2>&1
    ts "timing exit code $?"
fi
RUNGS="140"; [ "${RUNG280:-0}" = "1" ] && RUNGS="140 280"
for R in $RUNGS; do
    # shellcheck disable=SC2086
    python scripts/36_train_refiners.py --mix /workspace/data/mix_quick --rung "$R" --arms $ARMS --max_samples "$MS" \
        --chunk "$([ "$R" = 140 ] && echo 6 || echo 3)" --out "$CK" > "$L/train_$R.log" 2>&1
    ts "train rung $R exit code $?"
    mkdir -p "$RES/refiner/rung$R"; cp "$CK/rung$R/summary.json" "$CK/rung$R/train_log.jsonl" "$RES/refiner/rung$R/" 2>/dev/null
    python scripts/37_eval_refiners.py --ckpt_dir "$CK/rung$R" --rung "$R" --out "$RES/refiner/rung$R" --n "$EN" > "$L/eval_$R.log" 2>&1
    ts "eval rung $R exit code $?"
done
ts "PIPELINE DONE"
