#!/usr/bin/env bash
# Refiner run 2 (2026-11-16), GPU pipeline: step 3a (transfer evaluation of the run-1 checkpoints),
# next-budget stock rows, Run A, Run B, Run C. Stages run in order; each is resumable (evaluations
# resume from their prediction files; a finished training is skipped if its summary exists).
# The pod stops itself when the pipeline ends (also on failure), after STOP_GRACE seconds.
#   GIT_COMMIT=<hash> STAGES="3a next A B C" nohup bash scripts/run_run2.sh > /workspace/results_run2/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-600}s"
    sleep "${STOP_GRACE:-600}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
RES=${RES:-/workspace/results_run2}; CK=${CK:-/workspace/ckpt_refiner2}; L=$RES/logs; mkdir -p "$L" "$CK"
STAGES=${STAGES:-"3a next A B C"}
FAST=${FAST:-1}; N=${N:-2000}
DOCS="InfographicVQA DocVQA"; TSETS="ChartQA TextVQA OCRBench AI2D MMStar POPE"
ARMS_A="conv:0 conv:1 conv:2 pconv:0 pconv:1 pconv:2 pconvL:0 pconvL:1 pconvL:2 convL:0 convL:1 convL:2 pconv:0:-docvqa pconv:0:-infographic_vqa conv:0:-docvqa conv:0:-infographic_vqa"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
ts "code at $(pwd), commit $GIT_COMMIT; stages: $STAGES; results $RES"

ev() {  # rung out sets... -- ckpt args
    local R=$1 OUT=$2; shift 2
    python scripts/40_eval_transfer.py --rung "$R" --out "$OUT" --n "$N" --fast "$FAST" --fast_check 10 "$@" >> "$L/eval_$(basename "$(dirname "$OUT")")_$(basename "$OUT").log" 2>&1
    ts "eval $OUT exit $?"
}
tr_() {  # name rung teacher mix max warmup chunk saveat arms...
    local NAME=$1 R=$2 T=$3 MIX=$4 MS=$5 WU=$6 CH=$7 SA=$8; shift 8
    local OD="$CK/$NAME/rung${R}_t${T}"
    if [ -s "$OD/summary.json" ]; then ts "train $NAME $R already done"; return 0; fi
    # shellcheck disable=SC2086
    python scripts/42_train_refiners2.py --mix "$MIX" --rung "$R" --teacher "$T" --max_samples "$MS" --warmup "$WU" --chunk "$CH" \
        ${SA:+--save_at $SA} --out "$CK/$NAME" --arms "$@" > "$L/train_${NAME}_${R}.log" 2>&1
    local c=$?; ts "train $NAME rung $R exit $c"
    mkdir -p "$RES/$NAME"; cp "$OD/summary.json" "$RES/$NAME/train_summary_rung${R}.json" 2>/dev/null; cp "$OD/train_log.jsonl" "$RES/$NAME/train_log_rung${R}.jsonl" 2>/dev/null
    return $c
}

if has 3a; then
    for R in 140 280; do
        # shellcheck disable=SC2086
        ev "$R" "$RES/transfer_old/rung$R" --sets $TSETS --ckpt "=/workspace/ckpt_refiner/rung$R/*_[012]_final.pt"
    done
fi
if has next; then
    for B in 280 560; do
        # shellcheck disable=SC2086
        ev "$B" "$RES/stock_next/b$B" --sets $DOCS
    done
fi
if has A; then
    for R in 140 280; do
        # shellcheck disable=SC2086
        tr_ runA "$R" $((4 * R)) /workspace/data/mix_quick 4000 20 "$([ "$R" = 140 ] && echo "${CHUNK_A140:-8}" || echo "${CHUNK_A280:-4}")" "" $ARMS_A || continue
        # shellcheck disable=SC2086
        ev "$R" "$RES/runA/rung$R" --sets $DOCS $TSETS --ckpt "=$CK/runA/rung${R}_t$((4 * R))/*_final.pt"
    done
fi
if has B; then
    X=$(python scripts/44_choose_runB_arm.py --runA "$RES/runA" --out "$RES/runB_choice.json") || { ts "runB choice failed"; exit 1; }
    ts "Run B 5M arm: $X ($(cat "$RES/runB_choice.json" | tr -d '\n'))"
    until [ -s /workspace/data/mix_32k/dedup_report.json ]; do ts "waiting for mix_32k"; sleep 120; done
    # samples = rows of the large mix (about 32,000 asked; fewer if infographic_vqa runs out, see scripts/43);
    # warmup scaled like the steps: 20 x N / 4,000 (160 at 32,000); cosine over the whole run
    MSB=$(python -c "import json; print(json.load(open('/workspace/data/mix_32k/dedup_report.json'))['n'])")
    WUB=$((20 * MSB / 4000)); ts "Run B: $MSB samples, warmup $WUB steps"
    for R in 140 280; do
        T=$((4 * R)); OD="$CK/runB/rung${R}_t$T"
        tr_ runB "$R" "$T" /workspace/data/mix_32k "$MSB" "$WUB" "$([ "$R" = 140 ] && echo "${CHUNK_B140:-6}" || echo "${CHUNK_B280:-6}")" "8000 16000" \
            conv:0 conv:1 pconv:0 pconv:1 "$X:0" "$X:1" || continue
        # shellcheck disable=SC2086
        ev "$R" "$RES/runB/rung$R" --sets $DOCS $TSETS --ckpt "s8000=$OD/*_s8000.pt" --ckpt "s16000=$OD/*_s16000.pt" --ckpt "final=$OD/*_final.pt"
    done
fi
if has C; then
    tr_ runC 560 1120 /workspace/data/mix_quick 4000 20 "${CHUNK_C:-4}" "" conv:0 conv:1 pconv:0 pconv:1 && {
        # shellcheck disable=SC2086
        ev 1120 "$RES/stock_next/b1120" --sets $DOCS
        # shellcheck disable=SC2086
        ev 560 "$RES/runC/rung560" --sets $DOCS $TSETS --ckpt "=$CK/runC/rung560_t1120/*_final.pt"
    }
fi
ts "PIPELINE DONE"
