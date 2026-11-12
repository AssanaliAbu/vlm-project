#!/usr/bin/env bash
# One-off environment setup for the mixed-token oracle test (no training data needed).
# Expects /workspace/code.tar.gz (git archive, prefix code/<commit>/; it contains outputs/answer_locs/).
#   nohup bash /workspace/pod_setup_mixed.sh > /workspace/setup.log 2>&1 &
set -euo pipefail
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1
cd /workspace
mkdir -p data results logs_mixed
tar xzf code.tar.gz --no-same-owner -C /workspace
python3 -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow pyyaml safetensors
pip install -q rapidocr-onnxruntime==1.4.4 onnxruntime==1.23.2   # OCR for answer locations (CPU)
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1
echo "[$(date -u +%T)] model downloaded"
echo "SETUP DONE"
