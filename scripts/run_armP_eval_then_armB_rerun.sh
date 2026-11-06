#!/usr/bin/env bash
# Pod pipeline (2026-11-06): wait for Arm P training -> eval Arm P -> re-run Arm B on committed
# code -> eval it. Run from a `git archive` checkout: /workspace/code/<commit>/
#   GIT_COMMIT=<hash> nohup bash scripts/run_armP_eval_then_armB_rerun.sh > /workspace/pipeline.log 2>&1 &
set -euo pipefail
: "${GIT_COMMIT:?set GIT_COMMIT to the checked-out commit}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT
source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT"

# 1) Arm P training was launched from commit 7a47506; wait for it to finish
until grep -q '^DONE' /workspace/train_armP.log; do sleep 30; done
echo "[$(date -u +%FT%TZ)] Arm P training done"

# 2) evaluate Arm P (6x6 pooling + fine-tuned projector)
python scripts/09_eval_quick.py --ckpt "/workspace/ckpt/armnone+P_quick_s0/merger_final.pt" \
    --name armP-6x6 > /workspace/eval_armP.log 2>&1
echo "[$(date -u +%FT%TZ)] Arm P eval done"

# 3) re-run Arm B on committed code (separate output dir; the original run is kept)
python scripts/08_train.py --arm B --mix /workspace/data/mix_quick --max_samples 4000 \
    --out /workspace/ckpt_rerun > /workspace/train_armB_rerun.log 2>&1
echo "[$(date -u +%FT%TZ)] Arm B re-run training done"

# 4) evaluate the re-run
python scripts/09_eval_quick.py --ckpt /workspace/ckpt_rerun/armB_quick_s0/merger_final.pt \
    --name armB-6x6-rerun > /workspace/eval_armB_rerun.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
