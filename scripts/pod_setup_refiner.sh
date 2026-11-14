#!/usr/bin/env bash
# One-off environment setup for the refiner / strict-timing pod (2026-11-14).
# Expects /workspace/code.tar.gz (git archive, prefix code/<commit>/).
#   CODE=/workspace/code/<commit> nohup bash $CODE/scripts/pod_setup_refiner.sh > /workspace/setup.log 2>&1 &
# Builds the same fixed training mix as the hybrid pilot (4,000 rows, seed 0) and checks its
# manifest hash against the copy in the repository.
set -euo pipefail
: "${CODE:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1
cd /workspace
mkdir -p data results
python3 -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow pyyaml safetensors
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
echo "[$(date -u +%T)] env ready"
( hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1 && echo "[$(date -u +%T)] model downloaded" ) &
cd "$CODE"
python scripts/06_build_train_mix.py --n "${MIX_N:-4000}" --hashes outputs/results/smoke_armA/data/eval_hashes.json --out /workspace/data/mix_quick
echo "[$(date -u +%T)] mix built"
sha256sum /workspace/data/mix_quick/manifest.jsonl outputs/results/smoke_armA/data/mix_quick/manifest.jsonl || true
wait
echo "SETUP DONE"
