#!/usr/bin/env bash
# Hybrid pilot pipeline (2026-11-10): step-0 gate -> latency -> train+eval arm H -> train+eval
# control Bwide -> STOP THE POD (always, also on failure). Run from a `git archive` checkout:
#   GIT_COMMIT=<hash> nohup bash scripts/run_hybrid_pilot.sh > /workspace/hybrid_pipeline.log 2>&1 &
set -euo pipefail
: "${GIT_COMMIT:?set GIT_COMMIT to the checked-out commit}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT
MIX=/workspace/data/mix_quick; CK=/workspace/ckpt_hybrid; L=/workspace/logs_hybrid
mkdir -p "$L"

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-420}s"
    sleep "${STOP_GRACE:-420}"   # lets the local watcher pull the last results off-pod (rule 8)
    # the pod's own scoped key/id live in PID 1's environment, not in SSH sessions
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ts "code at $(pwd), commit $GIT_COMMIT"

python scripts/10_step0_hybrid.py --arm H --mix "$MIX" --full 20 > "$L/step0_H.log" 2>&1
python scripts/10_step0_hybrid.py --arm Bwide > "$L/step0_Bwide.log" 2>&1
ts "step-0 passed for H and Bwide"

python scripts/13_latency.py > "$L/latency.log" 2>&1
ts "latency done"

for ARM in H Bwide; do
    python scripts/11_train_hybrid.py --arm "$ARM" --mix "$MIX" --max_samples 4000 --out "$CK" \
        > "$L/train_$ARM.log" 2>&1
    ts "train $ARM done"
    python scripts/12_eval_hybrid.py --ckpt "$CK/hyb${ARM}_quick_s0/merger_final.pt" --name "hyb$ARM" \
        --compare armB-6x6-rerun hybH > "$L/eval_$ARM.log" 2>&1
    ts "eval $ARM done"
done
ts "PIPELINE DONE"
