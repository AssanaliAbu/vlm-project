#!/usr/bin/env bash
# One-off environment setup for the Qwen2.5-VL-7B comparison (lmms-eval + our plugin model).
# Expects /workspace/code.tar.gz (git archive, prefix code/<commit>/).
#   nohup bash /workspace/pod_setup_qwen.sh > /workspace/setup.log 2>&1 < /dev/null &
set -euo pipefail
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1
# a PyPI download timed out during the first setup of pod a0yxwgdp9xwmh8 (2026-11-13)
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
cd /workspace
mkdir -p results logs_qwen
tar xzf code.tar.gz --no-same-owner -C /workspace
python3 -m venv --system-site-packages /workspace/venv_qwen
source /workspace/venv_qwen/bin/activate
pip install -q transformers==5.15.0 accelerate datasets pillow safetensors qwen-vl-utils
# lmms-eval at the commit whose qwen2_5_vl wrapper and task files we read (2026-11-11)
pip install -q "lmms_eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@c26b6b2713c3ec155962ff990f956bf78e0efe45"
pip install -q transformers==5.15.0   # keep the version our code was written against
python -c "import torch, transformers, lmms_eval, qwen_vl_utils; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
# The six benchmarks are public, but lmms-eval's task files ask for a saved Hugging Face token
# (token: True) and fail without one. Same data, prompts and metrics; only the login requirement goes.
TASKS=$(python -c "import lmms_eval, os; print(os.path.join(os.path.dirname(lmms_eval.__file__), 'tasks'))")
for t in docvqa chartqa vstar_bench ocrbench pope realworldqa; do
    # "|| true": grep exits 1 for a folder without the flag (vstar_bench), which under
    # "set -euo pipefail" silently ended the first version of this script
    grep -rl "token: True" "$TASKS/$t" | xargs -r sed -i 's/token: True/token: False/' || true
done
echo "token flags left: $(grep -rl 'token: True' $TASKS/docvqa $TASKS/chartqa $TASKS/vstar_bench $TASKS/ocrbench $TASKS/pope $TASKS/realworldqa | wc -l || true)"
hf download Qwen/Qwen2.5-VL-7B-Instruct > /workspace/model_dl.log 2>&1
echo "[$(date -u +%T)] model downloaded"
echo "SETUP DONE"
