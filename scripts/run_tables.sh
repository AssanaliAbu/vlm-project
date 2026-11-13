#!/usr/bin/env bash
# Selector action tables (scripts/30) for both validation sets and the training mix, then stop
# the pod after a grace period (always, also on failure).
#   GIT_COMMIT=<hash> MIX_N=3000 N_DOC=3000 nohup bash scripts/run_tables.sh > /workspace/tables_pipeline.log 2>&1 < /dev/null &
# N_DOC / N_INFO limit the validation tables to the first n questions (default: all); the tables
# are resumable, so a later run with a larger n continues where this one stopped.
# Smoke test: N=12 MIX_N=40 NO_STOP=1 OUT=/workspace/results/tables_smoke bash scripts/run_tables.sh
# The training mix (CPU: download, hash, de-duplicate against the evaluation images) is built in
# the background while the two validation tables use the GPU; the mix table starts when the
# first validation table has finished (two model copies fit on a 48 GB card, three do not).
set -uo pipefail
: "${GIT_COMMIT:?}"
export HF_HOME=/workspace/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT

stop_pod() {
    code=$?
    echo "[$(date -u +%FT%TZ)] pipeline exit code $code; stopping pod in ${STOP_GRACE:-1800}s"
    sleep "${STOP_GRACE:-1800}"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi

source /workspace/venv/bin/activate
cd "$(dirname "$0")/.."
OUT=${OUT:-/workspace/results/tables}
LOGS=/workspace/logs_tables/$(basename "$OUT")
MIX_N=${MIX_N:-6000}
MIX=/workspace/data/mix_sel_$MIX_N
HASHES=outputs/results/smoke_armA/data/eval_hashes.json   # InfographicVQA val + DocVQA val image hashes (rule 4)
N_ARG=""; [ -n "${N:-}" ] && N_ARG="--n $N"            # smoke tests: the same limit for all three tables
DOC_ARG=$N_ARG; [ -n "${N_DOC:-}" ] && DOC_ARG="--n $N_DOC"
INFO_ARG=$N_ARG; [ -n "${N_INFO:-}" ] && INFO_ARG="--n $N_INFO"
mkdir -p "$OUT" "$LOGS" /workspace/data
echo "[$(date -u +%FT%TZ)] code at $(pwd), commit $GIT_COMMIT; out $OUT; mix $MIX; n ${N:-all}; doc ${DOC_ARG:-all}; info ${INFO_ARG:-all}"

MIXPID=""
if [ ! -f "$MIX/dedup_report.json" ]; then
    python scripts/06_build_train_mix.py --n "$MIX_N" --hashes "$HASHES" --out "$MIX" > "$LOGS/build_mix.log" 2>&1 &
    MIXPID=$!
fi
# shellcheck disable=SC2086
python scripts/30_action_tables.py --source val:DocVQA --out "$OUT/val_docvqa" $DOC_ARG > "$LOGS/val_docvqa.log" 2>&1 &
P1=$!
sleep 120   # let the first model copy finish loading before the second starts (host RAM)
# shellcheck disable=SC2086
python scripts/30_action_tables.py --source val:InfographicVQA --out "$OUT/val_infovqa" $INFO_ARG > "$LOGS/val_infovqa.log" 2>&1 &
P2=$!
if [ -n "$MIXPID" ]; then wait "$MIXPID"; echo "[$(date -u +%FT%TZ)] mix build exit code $?"; fi
wait -n "$P1" "$P2"; echo "[$(date -u +%FT%TZ)] first validation table finished (exit code $?)"
# shellcheck disable=SC2086
python scripts/30_action_tables.py --source "mix:$MIX" --out "$OUT/train_mix" $N_ARG > "$LOGS/train_mix.log" 2>&1 &
P3=$!
wait "$P1" "$P2" "$P3"
FAIL=0
for t in val_docvqa val_infovqa train_mix; do
    if grep -q "^DONE" "$LOGS/$t.log"; then echo "$t: $(grep 'questions written' "$LOGS/$t.log")"; else echo "$t: FAILED"; FAIL=1; fi
done
if [ "$FAIL" = 0 ]; then echo "[$(date -u +%FT%TZ)] PIPELINE DONE"; else echo "[$(date -u +%FT%TZ)] PIPELINE FAILED"; exit 1; fi
