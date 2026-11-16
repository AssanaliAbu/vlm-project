#!/usr/bin/env bash
# Environment setup for refiner run 2 (2026-11-16) on a pod whose /workspace volume holds the model
# cache (/workspace/hf_cache) and the run-1 checkpoints (/workspace/ckpt_refiner).
# venv and data go on the container disk (/root/local; pip on the volume was very slow on
# 2026-11-14), symlinked as /workspace/venv and /workspace/data; both are lost when the pod stops.
#   CODE=/root/code/<commit> nohup bash $CODE/scripts/pod_setup_run2.sh > /workspace/setup_run2.log 2>&1 < /dev/null &
set -euo pipefail
: "${CODE:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
mkdir -p /root/local/data /root/local/hf_cache /workspace/results_run2 /workspace/mix_32k_store
# /workspace is a network filesystem on some hosts (US-KS-2: MFS): keep the model cache on the
# container disk (loaded by every script), the 32K mix (about 9 GB, read slowly) on the volume
[ -e /workspace/hf_cache ] || ln -s /root/local/hf_cache /workspace/hf_cache
for l in venv data; do
    if [ -e /workspace/$l ] && [ ! -L /workspace/$l ]; then mv /workspace/$l /workspace/${l}_old_$(date +%s); fi
done
python3 -m venv --system-site-packages /root/local/venv
ln -sfn /root/local/venv /workspace/venv
ln -sfn /root/local/data /workspace/data
source /workspace/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors numpy
python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))"
echo "[$(date -u +%T)] env ready"
( hf download google/gemma-4-E4B-it > /workspace/model_dl.log 2>&1 && echo "[$(date -u +%T)] model downloaded" ) &
ln -sfn /workspace/mix_32k_store /root/local/data/mix_32k
cd "$CODE"
python scripts/06_build_train_mix.py --n 4000 --hashes outputs/results/smoke_armA/data/eval_hashes.json --out /workspace/data/mix_quick
want=$(python -c "import json; print(json.load(open('outputs/results/smoke_armA/data/mix_quick/dedup_report.json'))['manifest_sha256'])")
got=$(sha256sum /workspace/data/mix_quick/manifest.jsonl | cut -d' ' -f1)
echo "mix sha256 $got (expected $want)"
[ "$got" = "$want" ] || { echo "MIX SHA MISMATCH"; exit 1; }
ls /workspace/ckpt_refiner/rung140/*_final.pt /workspace/ckpt_refiner/rung280/*_final.pt | wc -l
wait
df -h /root /workspace
echo "SETUP DONE"
