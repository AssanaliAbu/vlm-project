#!/usr/bin/env bash
# Mixed-token oracle test (G1): OCR answer locations -> oracle test -> summary, then STOP THE POD
# (always, also on failure). All computation runs on the pod (user rule, 2026-11-12).
# Run from a `git archive` checkout:  /workspace/code/<commit>/
#   GIT_COMMIT=<hash> nohup bash scripts/run_mixed_oracle.sh > /workspace/mixed_pipeline.log 2>&1 &
set -euo pipefail
: "${GIT_COMMIT:?set GIT_COMMIT to the checked-out commit}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-600}s"
    sleep "${STOP_GRACE:-600}"   # time for results to be copied off the pod (rule 8)
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT"
# 1) OCR answer locations on the pod's CPUs (resumes from the rows shipped in the checkout)
python scripts/17_ocr_answer_locations.py --n_scan 400 --n_keep 250 \
    --out outputs/answer_locs/val_locs.jsonl > /workspace/logs_mixed/ocr.log 2>&1
echo "[$(date -u +%FT%TZ)] OCR done: $(wc -l < outputs/answer_locs/val_locs.jsonl) located questions"
# 2) the oracle test
python scripts/18_mixed_token_oracle.py --locs outputs/answer_locs/val_locs.jsonl \
    --out /workspace/results/mixed_oracle > /workspace/logs_mixed/mixed_oracle.log 2>&1
echo "[$(date -u +%FT%TZ)] oracle test done"
# 3) summary (paired stats; uses the stored stock predictions in the checkout)
python scripts/19_summarize_mixed.py --dir /workspace/results/mixed_oracle > /workspace/logs_mixed/summary.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
