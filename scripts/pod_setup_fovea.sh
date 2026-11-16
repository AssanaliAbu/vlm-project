#!/usr/bin/env bash
# Environment for the fovea gates (2026-11-16). venv and model cache on the container disk
# (/root/local; network volumes were slow for pip and model loading); results on /workspace.
#   CODE=/root/code/<commit> nohup bash $CODE/scripts/pod_setup_fovea.sh > /workspace/setup_fovea.log 2>&1 < /dev/null &
set -euo pipefail
: "${CODE:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
mkdir -p /root/local/hf_cache /workspace/results_fovea
python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy
python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))"
echo "[$(date -u +%T)] env ready"
hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1
echo "[$(date -u +%T)] model downloaded"
df -h /root /workspace
echo "SETUP DONE"
