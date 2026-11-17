#!/usr/bin/env bash
# Paper P4, device a, tail of the pipeline after drop items (1) and (2) of the P4 drop order (notes/decisions.md,
# 2026-11-17 21:25 UTC): the pipeline's bash was killed (SIGKILL, no trap) while its eval step kept running. This
# script waits for that eval process to end, checks "DONE" in its log, then runs the timing step WITHOUT the g50
# real-execution settings (as run_paper_p4.sh with NOREAL=1, same code dir and commit), appends "PAPERP4 DONE" to
# the pipeline log (ends the local watcher), and stops the pod GRACE s later unless $RES/NOSTOP appears. The
# pipeline's own safety stop (sleep timer) is left running.
#   CODE=/root/code/<commit> GIT_COMMIT=<commit> TAIL_COMMIT=<this script's commit> nohup bash run_paper_p4_tail.sh &
set -uo pipefail
: "${CODE:?}" "${GIT_COMMIT:?}" "${TAIL_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RES=/workspace/results_p4; L=$RES/logs_a; PL=$L/pipeline.log; GRACE=${GRACE:-120}
MODEL=google/gemma-4-E2B-it; REV=4adf15748de9e1a0097b6274cee9c15836c41c37
ts() { echo "[$(date -u +%FT%TZ)] $*" >> "$PL"; }
stop_pod() {
    ts "paper-p4 tail: stopping pod in ${GRACE}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( GRACE / 10 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 10; done
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
trap stop_pod EXIT
ts "paper-p4 tail started (tail script commit $TAIL_COMMIT, code $GIT_COMMIT): waiting for the eval process"
while pgrep -f "72_paper_p4.py .*--mode eval --out $RES/eval" > /dev/null; do sleep 30; done
grep -q "^DONE" "$L/eval.log" || { ts "FAILED: eval did not finish (no DONE in eval.log)"; ts "PAPERP4 DONE"; exit 2; }
ts "eval exit seen (DONE in eval.log)"
source /root/local/venv/bin/activate
cd "$CODE"
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); TH=${TH:-$(nproc)}
export OMP_NUM_THREADS=$TH
ts "start timing (drop item 1: no g50 real execution; threads $TH)"
python scripts/72_paper_p4.py --model $MODEL --revision $REV --threads "$TH" --device-tag a --mode timing --sample-n 300 \
    --out "$RES/timing_a" > "$L/timing.log" 2>&1
rc=$?; ts "timing exit code $rc"
ts "PAPERP4 DONE"
exit $rc
