#!/usr/bin/env bash
# Smoke test of refiner run 2: every script and arm on a few samples; throughput for the estimate.
#   GIT_COMMIT=<hash> nohup bash scripts/run_run2_smoke.sh > /workspace/results_run2_smoke/smoke.log 2>&1 < /dev/null &
# No pod stop here (the operator continues with the full run); a safety timer is set separately.
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
S=/workspace/results_run2_smoke; CK=/workspace/ckpt_smoke2; mkdir -p "$S" "$CK"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ALL="InfographicVQA DocVQA ChartQA TextVQA OCRBench AI2D MMStar POPE"
ARMS_A="conv:0 conv:1 conv:2 pconv:0 pconv:1 pconv:2 pconvL:0 pconvL:1 pconvL:2 convL:0 convL:1 convL:2 pconv:0:-docvqa pconv:0:-infographic_vqa conv:0:-docvqa conv:0:-infographic_vqa"
STEPS=${STEPS:-"e3a tA140 tA280 eA tB140 tC eC"}
has() { [[ " $STEPS " == *" $1 "* ]]; }
if has e3a; then
    python scripts/40_eval_transfer.py --rung 140 --out $S/e3a_140 --n 6 --fast 1 --fast_check 6 --sets $ALL \
        --ckpt "=/workspace/ckpt_refiner/rung140/*_[012]_final.pt" > $S/e3a_140.log 2>&1; ts "e3a 140 exit $?"
    python scripts/40_eval_transfer.py --rung 280 --out $S/e3a_280 --n 6 --fast 1 --fast_check 6 --sets $ALL \
        --ckpt "=/workspace/ckpt_refiner/rung280/*_[012]_final.pt" > $S/e3a_280.log 2>&1; ts "e3a 280 exit $?"
fi
# shellcheck disable=SC2086
has tA140 && { python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 140 --max_samples ${MS:-80} --chunk ${CH140:-8} \
    --out $CK/A --arms $ARMS_A > $S/tA140.log 2>&1; ts "tA140 exit $?"; }
# shellcheck disable=SC2086
has tA280 && { python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 280 --max_samples ${MS:-80} --chunk ${CH280:-4} \
    --out $CK/A --arms $ARMS_A > $S/tA280.log 2>&1; ts "tA280 exit $?"; }
has eA && { python scripts/40_eval_transfer.py --rung 140 --out $S/eA_140 --n 4 --fast 1 --fast_check 4 --sets $ALL \
    --ckpt "=$CK/A/rung140_t560/*_final.pt" > $S/eA_140.log 2>&1; ts "eA 140 exit $?"; }
has eA && { python scripts/40_eval_transfer.py --rung 280 --out $S/eA_280 --n 4 --fast 1 --fast_check 4 --sets $ALL \
    --ckpt "=$CK/A/rung280_t1120/*_final.pt" > $S/eA_280.log 2>&1; ts "eA 280 exit $?"; }
has tB140 && { python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 140 --max_samples ${MS:-80} --chunk 6 \
    --out $CK/B --save_at 40 --arms conv:0 conv:1 pconv:0 pconv:1 pconvL:0 pconvL:1 > $S/tB140.log 2>&1; ts "tB140 exit $?"; }
has tB280 && { python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 280 --max_samples ${MS:-80} --chunk 6 \
    --out $CK/B --save_at 40 --arms conv:0 conv:1 pconv:0 pconv:1 pconvL:0 pconvL:1 > $S/tB280.log 2>&1; ts "tB280 exit $?"; }
has tC && { python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 560 --teacher 1120 --max_samples ${MSC:-48} --chunk ${CHC:-4} \
    --out $CK/C --arms conv:0 conv:1 pconv:0 pconv:1 > $S/tC.log 2>&1; ts "tC exit $?"; }
has eC && { python scripts/40_eval_transfer.py --rung 560 --out $S/eC_560 --n 4 --fast 1 --fast_check 4 --sets $ALL \
    --ckpt "=$CK/C/rung560_t1120/*_final.pt" > $S/eC_560.log 2>&1; ts "eC 560 exit $?"; }
has eC && { python scripts/40_eval_transfer.py --rung 1120 --out $S/eN_1120 --n 4 --fast 1 --fast_check 4 --sets InfographicVQA DocVQA \
    > $S/eN_1120.log 2>&1; ts "eN 1120 exit $?"; }
ts "SMOKE DONE"
