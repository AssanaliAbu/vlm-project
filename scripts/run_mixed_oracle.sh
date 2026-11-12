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
# Layout since 2026-11-12 18:25 UTC: OCR runs in the background on the CPUs while the GPU test
# starts on the questions already located; a second, resuming pass covers what OCR adds.
LOCS="${LOCS:-outputs/answer_locs/val_locs.jsonl}"
OUT=/workspace/results/mixed_oracle
mkdir -p /workspace/logs_mixed /workspace/data
# 1) OCR answer locations (resumes from the rows already in $LOCS), time-limited
( timeout "${OCR_TIMEOUT:-2700}" python scripts/17_ocr_answer_locations.py --n_scan 400 --n_keep 250 \
    --threads 8 --out "$LOCS" > /workspace/logs_mixed/ocr2.log 2>&1 || true ) &
OCR_PID=$!
# 2) oracle test, pass 1, on a snapshot of the complete rows located so far
head -n "$(wc -l < "$LOCS")" "$LOCS" > /workspace/data/locs_pass1.jsonl
echo "[$(date -u +%FT%TZ)] pass 1 on $(wc -l < /workspace/data/locs_pass1.jsonl) located questions"
python scripts/18_mixed_token_oracle.py --locs /workspace/data/locs_pass1.jsonl --out "$OUT" \
    > /workspace/logs_mixed/mixed_oracle_pass1.log 2>&1
echo "[$(date -u +%FT%TZ)] pass 1 done"
# 3) wait for OCR, then pass 2 (skips every question finished in pass 1)
wait "$OCR_PID" || true
head -n "$(wc -l < "$LOCS")" "$LOCS" > /workspace/data/locs_pass2.jsonl
echo "[$(date -u +%FT%TZ)] OCR finished; pass 2 on $(wc -l < /workspace/data/locs_pass2.jsonl) located questions"
python scripts/18_mixed_token_oracle.py --locs /workspace/data/locs_pass2.jsonl --out "$OUT" \
    > /workspace/logs_mixed/mixed_oracle_pass2.log 2>&1
echo "[$(date -u +%FT%TZ)] pass 2 done"
# 4) summary (paired stats; uses the stored stock predictions in the checkout)
python scripts/19_summarize_mixed.py --dir "$OUT" > /workspace/logs_mixed/summary.log 2>&1
echo "[$(date -u +%FT%TZ)] PIPELINE DONE"
