#!/usr/bin/env bash
# One-off environment setup for pod 9yaespnw20v7jv (hybrid pilot). Logs to /workspace/setup.log
set -euo pipefail
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1
cd /workspace
mkdir -p data results/smoke_armA state_tmp logs_hybrid
tar xzf code.tar.gz --no-same-owner -C /workspace
tar xzf state.tar.gz --no-same-owner -C state_tmp
cp state_tmp/preds*.jsonl results/smoke_armA/
cp state_tmp/data/eval_hashes.json data/eval_hashes.json
python3 -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow pyyaml safetensors
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
echo "[$(date -u +%T)] env ready"
( hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1 && echo "[$(date -u +%T)] model downloaded" ) &
cd /workspace/code/199cebbfa99c16fcde466e55fd556cdc76570b8d
python scripts/06_build_train_mix.py --n 4000 --hashes /workspace/data/eval_hashes.json --out /workspace/data/mix_quick
echo "[$(date -u +%T)] mix built"
sha256sum /workspace/data/mix_quick/manifest.jsonl /workspace/state_tmp/data/mix_quick/manifest.jsonl
wait
echo "SETUP DONE"
