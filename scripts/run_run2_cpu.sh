#!/usr/bin/env bash
# CPU jobs of refiner run 2, run on the pod next to the GPU pipeline (never on an idle GPU):
# image hashes of the new evaluation sets (rule 4), then the ~32,000-row training mix.
#   GIT_COMMIT=<hash> nohup bash scripts/run_run2_cpu.sh > /workspace/results_run2/logs/cpu.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
D=/workspace/results_run2/dedup; mkdir -p "$D"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
for spec in echo840/OCRBench:default:test lmms-lab-encoder/ai2d:default:test Lin-Chen/MMStar:val:val \
            lmms-lab-encoder/POPE:default:test lmms-lab-encoder/ChartQA:default:test lmms-lab-encoder/textvqa:default:validation; do
    f="$D/hash_$(echo "$spec" | cut -d: -f1 | tr / _).json"
    [ -s "$f" ] || python scripts/06_eval_hashes.py "$f" "$spec"
    ts "hashes $spec exit $?"
done
# the old file holds InfographicVQA val + DocVQA val together; split it per set for the per-set report
python - <<'EOF'
import json, sys
sys.path.insert(0, "scripts")
d = json.load(open("outputs/results/smoke_armA/data/eval_hashes.json"))
json.dump(d, open("/workspace/results_run2/dedup/hash_docvqa_infovqa_val.json", "w"))
EOF
if [ "${SKIP_MIX:-0}" != "1" ] && [ ! -s /workspace/data/mix_32k/dedup_report.json ]; then
    python scripts/43_build_mix_large.py --base /workspace/data/mix_quick --n "${MIX_N:-32000}" --out /workspace/data/mix_32k \
        --hashes "$D"/hash_*.json
    ts "mix_32k exit $?"
    cp /workspace/data/mix_32k/dedup_report.json "$D/mix_32k_dedup_report.json"
fi
ts "CPU DONE"
