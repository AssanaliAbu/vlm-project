#!/usr/bin/env bash
# Environment for the single-prefill self-zoom (2026-11-17). venv and model cache on the container
# disk (/root/local). TORCH_INDEX (optional): install torch 2.8.0 / torchvision 0.23.0 from that
# wheel index into the venv (hosts whose driver is older than the image's CUDA 12.8, e.g. cu126).
#   CODE=/root/code/<commit> nohup bash $CODE/scripts/pod_setup_prefill.sh > /workspace/setup_pz.log 2>&1 < /dev/null &
set -euo pipefail
: "${CODE:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
mkdir -p /root/local/hf_cache /workspace/results_pz
python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
if [ -n "${TORCH_INDEX:-}" ]; then pip install -q torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_INDEX"; fi
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0), torch.cuda.is_available())"
echo "[$(date -u +%T)] env ready"
hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1
echo "[$(date -u +%T)] model downloaded"
free -g; df -h /root /workspace
echo "SETUP DONE"
