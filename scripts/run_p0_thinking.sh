#!/usr/bin/env bash
# P0 thinking-mode reference check (2026-11-17; rule in notes/decisions.md 16:00 UTC, stage 2 16:15 UTC).
#   selftest (batched vs batch-1) -> smoke (64 InfographicVQA questions, every row type; throughput)
#   -> WAIT for $RES/GO1 (one line of extra eval args, e.g. "" or "--t-sets InfographicVQA" or
#      "--t-sets InfographicVQA --n-info 300"; written after the cost projection is recorded)
#   -> stage 1 eval (500 + 500 subset) -> stage-1 summary (scripts/61)
#   -> WAIT for $RES/GO2 ("run" = stage 2: thinking rows on all InfographicVQA validation questions;
#      anything else = end) -> stage 2 eval -> end.
# The pod does NOT stop between the stages (it waits for GO2). The exit trap stops the pod STOP_GRACE s
# after the pipeline ends (also on failure); a separate hard safety stop timer is armed at setup.
#   GIT_COMMIT=<hash> nohup bash scripts/run_p0_thinking.sh > /workspace/results_p0t/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
stop_pod() {
    code=$?
    ts "p0-thinking pipeline exit code $code; stopping pod in ${STOP_GRACE:-300}s"
    sleep "${STOP_GRACE:-300}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
source /root/local/venv/bin/activate
cd "$(dirname "$0")/.."
RES=${RES:-/workspace/results_p0t}; L=$RES/logs; mkdir -p "$RES" "$L"
P="python scripts/60_thinking_check.py"
ts "code at $(pwd), commit $GIT_COMMIT; results $RES"
fail() { ts "$1"; ts "P0THINK DONE"; exit 3; }
wait_for() {  # file, seconds
    for _ in $(seq 1 $(( $2 / 15 ))); do [ -f "$1" ] && return 0; sleep 15; done
    return 1
}

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    $P --mode selftest --out "$RES/selftest" > "$L/selftest.log" 2>&1 || fail "SELFTEST FAILED"
fi
ts "selftest passed"
if ! grep -q "^DONE" "$L/smoke.log" 2>/dev/null; then
    $P --mode eval --sets InfographicVQA --n-info "${SMOKE_N:-64}" --out "$RES/smoke" > "$L/smoke.log" 2>&1 || fail "SMOKE FAILED"
fi
ts "SMOKE DONE"
ts "waiting for $RES/GO1"
wait_for "$RES/GO1" "${GO_WAIT:-3600}" || fail "no GO1 within ${GO_WAIT:-3600}s"
X=$(head -n 1 "$RES/GO1"); ts "GO1: extra args '$X'"
# shellcheck disable=SC2086
$P --mode eval --out "$RES/eval" $X > "$L/eval1.log" 2>&1
ts "stage 1 eval exit code $?"
grep -q "^DONE" "$L/eval1.log" || fail "STAGE 1 EVAL FAILED"
python scripts/61_thinking_check_summary.py --dir "$RES" --stored outputs/results/prefill_zoom_v2/test/preds.jsonl \
    --p1 /nonexistent > "$L/summary1.log" 2>&1 || fail "SUMMARY 1 FAILED"
ts "STAGE1 DONE: $(head -n 1 "$L/summary1.log")"
ts "waiting for $RES/GO2"
wait_for "$RES/GO2" "${GO_WAIT:-3600}" || fail "no GO2 within ${GO_WAIT:-3600}s"
if [ "$(head -n 1 "$RES/GO2")" = "run" ]; then
    $P --mode eval --out "$RES/eval" --sets InfographicVQA --full --modes t > "$L/eval2.log" 2>&1
    ts "stage 2 eval exit code $?"
else
    ts "GO2 = '$(head -n 1 "$RES/GO2")': stage 2 not run"
fi
ts "P0THINK DONE"
