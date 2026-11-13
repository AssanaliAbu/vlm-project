#!/usr/bin/env bash
# Qwen2.5-VL-7B gate: (1) calibration on DocVQA questions with known answer positions,
# (2) lmms-eval on the first LIMIT questions of docvqa_val, chartqa and vstar_bench for the
# baseline (full), the low-resolution baseline, our attention crop (band and box) and random
# crops, (3) summary. Stops the pod after a grace period (always, also on failure).
#   GIT_COMMIT=<hash> nohup bash scripts/run_qwen_gate.sh > /workspace/qwen_gate_pipeline.log 2>&1 < /dev/null &
set -euo pipefail
: "${GIT_COMMIT:?set GIT_COMMIT to the checked-out commit}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-1800}s"
    sleep "${STOP_GRACE:-1800}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT

source /workspace/venv_qwen/bin/activate
cd "$(dirname "$0")/.."
export LMMS_EVAL_PLUGINS=vlm_plugin PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-/workspace/results/qwen_gate}"; LOGS=/workspace/logs_qwen
LIMIT="${LIMIT:-500}"; TASKS="${TASKS:-docvqa_val,chartqa,vstar_bench}"; FRAC="${FRAC:-0.25}"
MODEL=Qwen/Qwen2.5-VL-7B-Instruct
mkdir -p "$OUT" "$LOGS"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ts "code at $(pwd), commit $GIT_COMMIT; tasks $TASKS, limit $LIMIT, crop fraction $FRAC"

python scripts/26_qwen_calibrate.py --locs outputs/answer_locs/val_locs.jsonl --out "$OUT/calib" \
    --frac "$FRAC" ${CALIB_ARGS:-} > "$LOGS/calib.log" 2>&1
KIND=$(python -c "import json; print(json.load(open('$OUT/calib/calib.json'))['chosen_kind'])")
LAYER=$(python -c "import json; print(json.load(open('$OUT/calib/calib.json'))['chosen_layer'])")
ts "calibration done: attention kind $KIND, layer $LAYER"

run() {  # run <name> <model_args...>
    name=$1; shift
    python -m lmms_eval --model qwen2_5_vl_attncrop \
        --model_args "pretrained=$MODEL,log_path=$OUT/tokens_$name.jsonl,$*" \
        --tasks "$TASKS" --limit "$LIMIT" --batch_size 1 --output_path "$OUT/$name" --log_samples \
        > "$LOGS/lmms_$name.log" 2>&1
    # lmms-eval exits 0 even when the evaluation raised; require a results file
    if ! find "$OUT/$name" -name "*results*.json" 2>/dev/null | grep -q .; then
        ts "$name FAILED: no results file (see $LOGS/lmms_$name.log)"; exit 1
    fi
    ts "$name done"
}
RUNS="${RUNS:-full low attn_band attn_box random_band random_box}"   # subset, e.g. RUNS="attn_band attn_box"
want() { case " $RUNS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
if want full; then run full mode=full; fi
if want low; then run low mode=low; fi
if want attn_band; then run attn_band "mode=attn,kind=$KIND,layer=$LAYER,shape=band,frac=$FRAC"; fi
if want attn_box; then run attn_box "mode=attn,kind=$KIND,layer=$LAYER,shape=box,frac=$FRAC"; fi
if want random_band; then run random_band "mode=random,shape=band,frac=$FRAC"; fi
if want random_box; then run random_box "mode=random,shape=box,frac=$FRAC"; fi
python scripts/27_qwen_gate_summary.py --dir "$OUT" > "$LOGS/summary.log" 2>&1
ts "PIPELINE DONE"
