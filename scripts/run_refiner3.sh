#!/usr/bin/env bash
# Refiner run 3 (rule: notes/decisions.md, "Refiner run 3 rule (coordinator)" + amendments of 2026-11-21). ONE pipeline on
# one pod, resume-safe (re-run the same command after a container restart; finished stages are skipped, training resumes
# from resume.pt, evaluations resume from their prediction files):
#   commit check -> setup -> data (06 base mix + 43 28k mix, both sha-checked; 88 split with the near-duplicate guard)
#   -> [CPU, in the background] preflight of every row (93 rows) + evaluation qid -> dHash map (93 evalmap)
#   -> selftest (89 step-0 / frozen / suffix / cached-teacher checks at both rungs, resume test with 90, a 3-question
#      scripts/40 smoke with the full 19-row main batch at rung 280) -> wait for the preflight (fatal on any failed row)
#   -> dry run (1,000 training rows per rung, six arms, 250 held-out rows uncached + cached + 4k reference pass; dry
#      evaluation timing with the real row counts; 90 project against the real deadline)
#   -> [MODE=full only] WAIT for $RES/GO -> cost re-check (refuses unless the work fits before the hard stop, or GO has
#      OVERRIDE_CAP=1) -> train 140 -> select -> main eval 140 -> train 280 -> select -> main eval 280 -> transfer eval
#      (both rungs) -> summary (91) + figure (92) -> REFINER3 DONE.
# MODE=selftest or MODE=dry end after that stage (the pod then stops: container disk, model and mixes are lost).
#
# GO file: KEY=VALUE lines only, keys TRANSFER_SETS (subset of OCRBench AI2D MMStar POPE ChartQA TextVQA, may be empty),
# REEVAL_4K_CONV (0|1, default 1), CHUNK140 / CHUNK280 (1..12), OVERRIDE_CAP (0|1; only on the user's word). A file with
# anything else is renamed GO.bad_<epoch> and the pipeline keeps waiting (same GO_WAIT) for a corrected one; write GO
# atomically (GO.tmp, then mv). The file is parsed, never sourced. One instance per pod (flock on /tmp/refiner3_pipeline.lock). Launch-time env (not GO): EVAL_SPLIT=1 splits the main evaluation
# into one job per arm family (each with its own stock and 4k rows) if 19 rows do not fit.
#
# Stops: exit trap stops the pod STOP_GRACE (900) s after the pipeline ends (FAIL_GRACE 900 s after a failure) unless
# $RES/NOSTOP exists (or NO_STOP=1 at launch). HARD STOP: an absolute deadline, written on the first start, at
#   billed start (container start - PRE_POD_S 600 s) + CAP_USD / PRICE hours - 30 min   ($13 / $0.72 -> $12.64 of pod time),
# enforced by a background timer of this script; it survives restarts (the deadline file is on the volume). Every
# runpodctl stop is retried with backoff and logged to $RES/logs/safety.log.
#
# OPERATOR NOTES
#   * SIGTERM / SIGINT / SIGHUP to this script run the exit trap, i.e. the pod STOPS after the grace unless NOSTOP exists.
#   * The hard-stop timer is a separate process (`pgrep -af refiner3-hard-stop-timer`): it survives `pkill -f run_refiner3.sh`
#     and relaunches; every launch, and every refused second launch, makes sure one is alive.
#   * Relaunch procedure: touch $RES/NOSTOP; kill the running pipeline (pkill -f run_refiner3.sh; pkill -f 'scripts/(89|40|93)_');
#     wait until no python job is left (nvidia-smi); rm $RES/NOSTOP; start the launch command again (same GIT_COMMIT, same tree).
#     Training continues from resume.pt; the deadline is NOT reset.
#   * The code tree must be a `git archive` of GIT_COMMIT (scripts/.archive_commit is filled by export-subst and compared).
#   * Reused pod (another experiment ran on it before): launch with RUN_START_EPOCH=<epoch seconds of the moment this run's
#     work starts on the pod, i.e. the code copy>. The deadline is then anchored there instead of at the container start; the
#     money spent before it belongs to the other experiment's budget entry. Validated (not in the future, at most 24 h old),
#     persisted on the first start like the container anchor; a later launch with another value is ignored (loud line).
#     Before launching on a reused pod: (1) the other pipeline has finished and no python job of it is left (nvidia-smi);
#     (2) touch its NOSTOP file(s) (P10: /workspace/results_p10/NOSTOP_<tag>), because SIGTERM runs its exit trap, then
#     `pkill -f run_paper_p10.sh` (kills its pipeline shell and its safety-timer subshell, which would otherwise stop the pod
#     when it fires) and check `pgrep -af run_paper_p10` is empty; (3) /workspace/results_r3 and /workspace/ckpt_r3 must not
#     exist yet (a stale deadline file would be reused); (4) at least ~30 GB free on /root (df -h /root).
#   GIT_COMMIT=<full or short hash> MODE=full nohup bash scripts/run_refiner3.sh > /workspace/results_r3/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
MODE=${MODE:-full}
case "$MODE" in selftest|dry|full) ;; *) echo "MODE must be selftest, dry or full"; exit 2;; esac
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_r3}; CK=${CK:-/workspace/ckpt_r3}; REF4K=${REF4K:-/workspace/ckpt_4k}; D=${DATA:-/root/local/data}
L=$RES/logs; mkdir -p "$RES" "$L" "$CK" "$D" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_retry() {   # $1 = reason
    podenv
    for i in 1 2 3 4 5 6 7 8; do
        echo "[$(date -u +%FT%TZ)] $1: runpodctl stop pod $RUNPOD_POD_ID (attempt $i)" >> "$L/safety.log"
        runpodctl stop pod "$RUNPOD_POD_ID" >> "$L/safety.log" 2>&1 && return 0
        sleep $(( 30 * i ))
    done
    echo "[$(date -u +%FT%TZ)] $1: STOP FAILED after 8 attempts" >> "$L/safety.log"; return 1
}
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-900}; else grace=${STOP_GRACE:-900}; fi
    ts "refiner-3 pipeline (MODE=$MODE) exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    ts "stopping the pod"; stop_retry "pipeline end (exit $code)"
}
CAP_USD=${CAP_USD:-13}; PRICE=${PRICE:-0.72}
# Hard-stop timer: ONE detached process per pod (setsid, own name), reading the persisted deadline; it survives a relaunch
# and `pkill -f run_refiner3.sh`; started only if none is alive. Cancel deliberately with: pkill -f refiner3-hard-stop-timer
timer_pid() { pgrep -f 'refiner3-hard-stop-[t]imer' | head -1; }
start_timer() {
    local t; t=$(timer_pid)
    if [ -n "$t" ]; then ts "hard-stop timer already alive (pid $t)"; return 0; fi
    [ -s "$RES/deadline_epoch" ] || return 1
    export -f podenv stop_retry; export L CAP_USD RES
    nohup setsid bash -c 'left=$(( $(cat "$RES/deadline_epoch") - $(date +%s) )); [ "$left" -gt 0 ] && sleep "$left"
        echo "[$(date -u +%FT%TZ)] HARD STOP (\$$CAP_USD cap, deadline)" >> "$L/safety.log"; stop_retry "hard stop"' \
        refiner3-hard-stop-timer > /dev/null 2>&1 9>&- < /dev/null &
    sleep 1; t=$(timer_pid)
    [ -n "$t" ] && ts "hard-stop timer started (pid $t, deadline $(date -u -d @"$(cat "$RES/deadline_epoch")" +%FT%TZ))"
    [ -n "$t" ]
}
# P5 / F3: one instance only; lock on container-local /tmp; fd 9 is closed for every child (9>&-); taken before the stop trap,
# so a refused second instance never stops the pod, and it makes sure a hard-stop timer is alive before it exits
LOCK=/tmp/refiner3_pipeline.lock
exec 9> "$LOCK"
if ! flock -n 9; then
    ts "REFUSED: another run_refiner3.sh holds $LOCK (pid(s) $(pgrep -f '[r]un_refiner3.sh' | tr '\n' ' ')); this instance exits without stopping the pod"
    if start_timer; then ts "the hard-stop timer is alive; nothing else changed"
    else ts "!!!!! no deadline file yet ($RES/deadline_epoch): the running instance is still starting and starts the timer itself; check $L/pipeline.log !!!!!"; fi
    exit 2
fi
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; trap 'exit 143' TERM INT HUP; fi
cd "$(dirname "$0")/.."

# ---- commit check (A7): the tree must be the git archive of GIT_COMMIT
SHIPPED=$(cat scripts/.archive_commit 2>/dev/null | tr -d '[:space:]')
case "$SHIPPED" in
    "$GIT_COMMIT"*) ;;
    '$Format'*|'') [ "${ALLOW_UNARCHIVED:-0}" = 1 ] || { ts "code tree is not a git archive (scripts/.archive_commit '$SHIPPED'); set ALLOW_UNARCHIVED=1 to accept"; exit 2; } ;;
    *) ts "GIT_COMMIT $GIT_COMMIT does not match the shipped tree $SHIPPED"; exit 2 ;;
esac

# ---- hard stop (absolute deadline, survives restarts)
CAP_S=$(python3 -c "print(int($CAP_USD / $PRICE * 3600))")
NOW=$(date +%s)
if [ -n "${RUN_START_EPOCH:-}" ]; then   # reused pod: anchor at the start of this run's work on it (validated)
    [[ "$RUN_START_EPOCH" =~ ^[0-9]+$ ]] || { ts "RUN_START_EPOCH '$RUN_START_EPOCH' is not an integer epoch"; exit 2; }
    [ "$RUN_START_EPOCH" -le "$NOW" ] || { ts "RUN_START_EPOCH $RUN_START_EPOCH is in the future"; exit 2; }
    [ "$RUN_START_EPOCH" -ge $(( NOW - 86400 )) ] || { ts "RUN_START_EPOCH $RUN_START_EPOCH is more than 24 h in the past"; exit 2; }
fi
if [ ! -s "$RES/deadline_epoch" ]; then
    if [ -n "${RUN_START_EPOCH:-}" ]; then
        BS=$RUN_START_EPOCH
        WHY="RUN_START_EPOCH $BS ($(date -u -d @"$BS" +%FT%TZ)): reused pod, money before it belongs to the other experiment's budget entry"
    else
        ET=$(ps -o etimes= -p 1 2>/dev/null | tr -d ' '); ET=${ET:-0}
        [ "$ET" -gt 0 ] 2>/dev/null || { ET=0; ts "!!!!! WARNING: container start time unreadable (ps -o etimes= -p 1 gave 0 / nothing): the billed start is anchored at NOW - ${PRE_POD_S:-600}s, so pod time before this pipeline is NOT counted !!!!!"; }
        BS=$(( NOW - ET - ${PRE_POD_S:-600} ))
        WHY="container start: now $NOW - container uptime ${ET}s - PRE_POD_S ${PRE_POD_S:-600}s (RUN_START_EPOCH not set: fresh pod assumed)"
    fi
    echo "$BS" > "$RES/billed_start_epoch"; echo $(( BS + CAP_S - 1800 )) > "$RES/deadline_epoch"; echo "$WHY" > "$RES/anchor_reason.txt"
    ts "billed-start anchor = $BS ($(date -u -d @"$BS" +%FT%TZ)), chosen now from $WHY"
else
    BS=$(cat "$RES/billed_start_epoch")
    ts "billed-start anchor = $BS ($(date -u -d @"$BS" +%FT%TZ)), persisted on the first start: $(cat "$RES/anchor_reason.txt" 2>/dev/null || echo 'reason not recorded')"
    if [ -n "${RUN_START_EPOCH:-}" ] && [ "$RUN_START_EPOCH" != "$BS" ]; then
        ts "!!!!! RUN_START_EPOCH=$RUN_START_EPOCH differs from the persisted anchor $BS: IGNORED, the persisted anchor and deadline are kept !!!!!"
    fi
fi
LEFT=$(( $(cat "$RES/deadline_epoch") - $(date +%s) ))
[ "$LEFT" -gt 60 ] || { ts "hard-stop deadline already passed"; exit 2; }
start_timer || { ts "could not start the hard-stop timer"; exit 2; }
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT (shipped $SHIPPED), MODE $MODE; CPU threads $TH (nproc $(nproc)); results $RES; hard stop in ${LEFT}s" \
   "($(date -u -d @"$(cat "$RES/deadline_epoch")" +%FT%TZ)); billed start estimate $(date -u -d @"$(cat "$RES/billed_start_epoch")" +%FT%TZ)"
fail() { ts "FAILED: $1"; ts "REFINER3 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" >> "$L/$name.log" 2>&1 9>&-; local rc=$?; ts "$name exit code $rc"; return $rc; }
ARMS="conv:0 conv:1 conv:2 attn:0 attn:1 attn:2"
RUNGS="140:560 280:1120"
CHUNK140=${CHUNK140:-6}; CHUNK280=${CHUNK280:-3}
chunk() { [ "$1" = 140 ] && echo "$CHUNK140" || echo "$CHUNK280"; }
A4K() { echo "$REF4K/outputs/ckpt_refiner/rung$1/attn_[012]_final.pt"; }                       # run-1 Transformer finals
C4K() { echo "$REF4K/outputs/ckpt_refiner2/runA/rung$1_t$(( 4 * $1 ))/conv_[012]_final.pt"; }   # run-2 Run A CNN finals

# ---- setup (idempotent)
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets==5.2.0 pillow safetensors numpy matplotlib > "$L/pip.log" 2>&1 9>&- || fail "pip"
python -c "import torch, torchvision, transformers, datasets, numpy; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, 'numpy', numpy.__version__, torch.cuda.get_device_name(0))" | tee -a "$L/env.log"
sha256sum "$(python -c 'import transformers.models.gemma4.modeling_gemma4 as m; print(m.__file__)')" >> "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; df -h /root /workspace >> "$L/env.log"
( cd "$REF4K" && sha256sum -c "$OLDPWD/outputs/results/refiner_run3/ref4k_sha256.txt" ) >> "$L/env.log" 2>&1 || fail "4k reference checkpoints missing or changed under $REF4K"
if ! grep -q "model download exit 0" "$L/model_dl.log" 2>/dev/null; then
    ( exec 9>&-; hf download google/gemma-4-E4B-it > "$L/model_dl.log" 2>&1; echo "model download exit $?" >> "$L/model_dl.log" ) &
    DL=$!
else DL=""; fi

# ---- data: base mix (06, sha 878b43aa...) -> 28k mix (43, sha 6fcbeda2...) -> split (88)
if [ ! -s "$D/mix_quick/dedup_report.json" ]; then
    step mix_quick python scripts/06_build_train_mix.py --n 4000 --hashes outputs/results/smoke_armA/data/eval_hashes.json --out "$D/mix_quick" || fail "06"
fi
want=$(python -c "import json; print(json.load(open('outputs/results/smoke_armA/data/mix_quick/dedup_report.json'))['manifest_sha256'])")
[ "$(sha256sum "$D/mix_quick/manifest.jsonl" | cut -d' ' -f1)" = "$want" ] || fail "base mix sha256 differs from $want"
if [ ! -s "$D/mix_32k/dedup_report.json" ]; then
    rm -rf "$D/mix_32k"
    step mix_32k python scripts/43_build_mix_large.py --base "$D/mix_quick" --n 32000 --out "$D/mix_32k" \
        --hashes outputs/results/refiner_run2/dedup/hash_*.json || fail "43"
fi
got=$(sha256sum "$D/mix_32k/manifest.jsonl" | cut -d' ' -f1)
ts "28k mix sha256 $got"
[ "$got" = 6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf ] || fail "28k mix sha256 differs from Run B's 6fcbeda2..."
mkdir -p "$RES/split"; cp "$D/mix_32k/dedup_report.json" "$RES/split/mix_32k_dedup_report.json"
if ! python -c "import json, sys; sys.exit(0 if 'near_bits' in json.load(open('$D/r3_split/split_report.json')) else 1)" 2>/dev/null; then
    [ -e "$D/r3_split" ] && { ts "existing split has no near-duplicate fields: rebuilding"; mv "$D/r3_split" "$D/r3_split_old_$(date +%s)"; }
    step split python scripts/88_refiner3_split.py --mix "$D/mix_32k" --out "$D/r3_split" --n_val 1000 --seed 0 --near 4 \
        --hashes outputs/results/refiner_run2/dedup/hash_*.json || fail "88"
fi
cp "$D/r3_split/split_report.json" "$RES/split/"
if [ -n "$DL" ]; then wait "$DL"; fi
grep -q "model download exit 0" "$L/model_dl.log" || fail "model download"

# ---- CPU checks in the background: every row through the processor (fatal), evaluation qid -> dHash map
PF=""; EM=""
if ! grep -q "PREFLIGHT PASSED" "$L/preflight.log" 2>/dev/null; then
    PW=$(( TH > 6 ? TH - 4 : 2 ))
    ( exec 9>&-; step preflight python scripts/93_refiner3_preflight.py rows --mix "$D/mix_32k" --split "$D/r3_split" --out "$RES/split/preflight.json" --workers "$PW" ) &
    PF=$!
fi
if [ ! -s "$RES/split/eval_qid_dhash.json" ]; then
    ( exec 9>&-; step evalmap python scripts/93_refiner3_preflight.py evalmap --split "$D/r3_split" --out "$RES/split/eval_qid_dhash.json" ) &
    EM=$!
fi
T89="python scripts/89_train_refiners3.py --mix $D/mix_32k --split $D/r3_split --threads $TH"

# ---- selftest (GPU)
if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    rm -rf "$CK/selftest_a" "$CK/selftest_b" "$CK/selftest_c" "$RES/selftest"
    ST="--rung 140 --arms $ARMS --chunk $CHUNK140 --max_train 40 --val_n 8 --val_every 2 --check_cache 1"
    # shellcheck disable=SC2086
    step selftest_a1 $T89 $ST --out "$CK/selftest_a" --stop_after_steps 3; rc=$?
    [ $rc = 3 ] || fail "selftest a1: expected exit code 3 (stop after step 3), got $rc"
    # shellcheck disable=SC2086
    step selftest_a2 $T89 $ST --out "$CK/selftest_a" || fail "selftest a2 (resume)"
    # shellcheck disable=SC2086
    step selftest_b $T89 $ST --out "$CK/selftest_b" --ref_ckpts "$(A4K 140)" "$(C4K 140)" || fail "selftest b (reference)"
    step selftest_resume python scripts/90_refiner3_tools.py resume_check --a "$CK/selftest_a/rung140_t560" --b "$CK/selftest_b/rung140_t560" || fail "resume check"
    # shellcheck disable=SC2086
    step selftest_c $T89 --rung 280 --arms $ARMS --chunk $CHUNK280 --max_train 16 --val_n 4 --val_every 1 --check_cache 1 \
        --ref_ckpts "$(A4K 280)" "$(C4K 280)" --out "$CK/selftest_c" || fail "selftest c (rung 280)"
    step selftest_select python scripts/90_refiner3_tools.py select --dir "$CK/selftest_c/rung280_t1120" || fail "select"
    # the full 19-row main batch at the larger rung (memory), 3 questions per set
    step selftest_eval python scripts/40_eval_transfer.py --rung 280 --out "$RES/selftest/eval280" --n 3 --fast 1 --fast_check 3 \
        --sets InfographicVQA DocVQA OCRBench --ckpt "28k=$CK/selftest_c/rung280_t1120/best/*_best.pt" \
        --ckpt "28kfinal=$CK/selftest_c/rung280_t1120/*_final.pt" --ckpt "4k=$(A4K 280)" --ckpt "4k=$(C4K 280)" || fail "eval smoke (19 rows)"
    for f in selftest_a1 selftest_a2 selftest_b selftest_c; do
        grep -h "\[rule 1\]\|\[rule 2\]\|\[suffix check\]\|\[cache check\]\|\[resume\]\|\[val 4k" "$L/$f.log" | sed "s/^/$f: /" >> "$L/selftest.log"
    done
    mkdir -p "$RES/selftest"; cp "$CK/selftest_b/rung140_t560/summary.json" "$RES/selftest/summary_b140.json"
    cp "$CK/selftest_c/rung280_t1120/summary.json" "$RES/selftest/summary_c280.json"
    echo "SELFTEST PASSED" >> "$L/selftest.log"; ts "SELFTEST PASSED"
fi
if [ -n "$PF" ]; then wait "$PF"; fi
grep -q "PREFLIGHT PASSED" "$L/preflight.log" || fail "preflight (see $L/preflight.log and $RES/split/preflight.json)"
if [ -n "$EM" ]; then wait "$EM" || ts "WARNING: evalmap failed; the summary's near-duplicate sensitivity line will be missing"; fi
[ "$MODE" = selftest ] && { ts "REFINER3 DONE"; exit 0; }

# ---- dry run: 1,000 training rows per rung; validation of 250 held-out rows at step 0 (uncached) and the end (cached)
DRYEV=()
for RT in $RUNGS; do
    R=${RT%:*}; DD="$CK/dry/rung${RT/:/_t}"
    if [ ! -s "$DD/summary.json" ]; then
        # shellcheck disable=SC2086
        step dry_$R $T89 --rung "$R" --arms $ARMS --chunk "$(chunk "$R")" --max_train 1000 --val_n 250 --val_every 100000 --resume 0 \
            --ref_ckpts "$(A4K "$R")" "$(C4K "$R")" --out "$CK/dry" || fail "dry run rung $R"
    fi
    step dry_select_$R python scripts/90_refiner3_tools.py select --dir "$DD" || fail "dry select rung $R"
    # evaluation timing with the real row counts (19 main rows, 7 transfer rows)
    # steady rate from the 2nd question on + per-set start-up (scripts/40 --time_log); a partial earlier attempt is discarded
    if ! grep -q "^DONE" "$L/dry_main_$R.log" 2>/dev/null; then
        rm -rf -- "$RES/dry/main$R"; rm -f -- "$RES/dry/time_main$R.jsonl"; mkdir -p "$RES/dry"
        step dry_main_$R python scripts/40_eval_transfer.py --rung "$R" --out "$RES/dry/main$R" --time_log "$RES/dry/time_main$R.jsonl" \
            --n 40 --fast 1 --fast_check 0 --sets InfographicVQA DocVQA --ckpt "28k=$DD/best/*_best.pt" --ckpt "28kfinal=$DD/*_final.pt" \
            --ckpt "4k=$(A4K "$R")" --ckpt "4k=$(C4K "$R")" || fail "dry main evaluation rung $R"
    fi
    if ! grep -q "^DONE" "$L/dry_transfer_$R.log" 2>/dev/null; then
        rm -rf -- "$RES/dry/transfer$R"; rm -f -- "$RES/dry/time_transfer$R.jsonl"; mkdir -p "$RES/dry"
        step dry_transfer_$R python scripts/40_eval_transfer.py --rung "$R" --out "$RES/dry/transfer$R" --time_log "$RES/dry/time_transfer$R.jsonl" \
            --n 30 --fast 1 --fast_check 0 --sets OCRBench AI2D MMStar POPE --ckpt "28k=$DD/best/*_best.pt" || fail "dry transfer evaluation rung $R"
    fi
    DRYEV+=("main:$R=$RES/dry/time_main$R.jsonl" "transfer:$R=$RES/dry/time_transfer$R.jsonl")
done
mkdir -p "$RES/dry"
for RT in $RUNGS; do cp "$CK/dry/rung${RT/:/_t}/summary.json" "$RES/dry/summary_rung${RT%:*}.json"; done
PROJ=(python scripts/90_refiner3_tools.py project --dry "$CK/dry" --split "$D/r3_split" --deadline "$RES/deadline_epoch"
      --billed_start "$RES/billed_start_epoch" --preflight "$RES/split/preflight.json" --price "$PRICE" --ck_full "$CK/full" --res "$RES"
      --eval_logs "${DRYEV[@]}")
"${PROJ[@]}" --out "$RES/dry/projection.json" > "$RES/dry/projection.txt" 2>&1 9>&-; prc=$?
cat "$RES/dry/projection.txt"
case $prc in
    0) ;;
    1) ts "!!! PROJECTION OVER THE HARD STOP: see $RES/dry/projection.txt; GO will be refused unless the work fits (e.g. TRANSFER_SETS=) or OVERRIDE_CAP=1" ;;
    *) ts "!!! PROJECTION ERROR (exit $prc, not a cost verdict): see $RES/dry/projection.txt; GO will be refused until it runs" ;;
esac
[ "$MODE" = dry ] && { ts "REFINER3 DONE"; exit 0; }

# ---- GO (the user's yes, relayed by the operator): parsed against an allow-list, never sourced
parse_go() {   # sets the GO variables; on any error: GO_ERR and return 1
    TRANSFER_SETS="OCRBench AI2D MMStar POPE"; REEVAL_4K_CONV=1; OVERRIDE_CAP=0; GO_ERR=""
    local line k v x
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%$'\r'}
        [[ -z "${line//[[:space:]]/}" || "$line" =~ ^[[:space:]]*# ]] && continue
        [[ "$line" =~ ^([A-Z0-9_]+)=(.*)$ ]] || { GO_ERR="malformed line '$line'"; return 1; }
        k=${BASH_REMATCH[1]}; v=${BASH_REMATCH[2]}
        if [[ "$v" =~ ^\"(.*)\"$ || "$v" =~ ^\'(.*)\'$ ]]; then v=${BASH_REMATCH[1]}; fi
        case "$k" in
            TRANSFER_SETS) for x in $v; do case "$x" in OCRBench|AI2D|MMStar|POPE|ChartQA|TextVQA) ;; *) GO_ERR="unknown transfer set '$x'"; return 1;; esac; done
                           TRANSFER_SETS=$v ;;
            REEVAL_4K_CONV|OVERRIDE_CAP) [[ "$v" =~ ^[01]$ ]] || { GO_ERR="$k must be 0 or 1, got '$v'"; return 1; }; printf -v "$k" '%s' "$v" ;;
            CHUNK140|CHUNK280) [[ "$v" =~ ^([1-9]|1[0-2])$ ]] || { GO_ERR="$k must be 1..12, got '$v'"; return 1; }; printf -v "$k" '%s' "$v" ;;
            *) GO_ERR="key '$k' is not allowed"; return 1 ;;
        esac
    done < "$RES/GO"
}
ts "waiting for $RES/GO"
GO_OK=0
for _ in $(seq 1 $(( ${GO_WAIT:-7200} / 15 ))); do
    if [ -f "$RES/GO" ]; then
        if parse_go; then GO_OK=1; break; fi
        BAD="$RES/GO.bad_$(date +%s)"; mv "$RES/GO" "$BAD"
        ts "!!!!! GO REJECTED: $GO_ERR (moved to $BAD); waiting for a corrected $RES/GO !!!!!"
    fi
    sleep 15
done
[ "$GO_OK" = 1 ] || fail "no valid GO within ${GO_WAIT:-7200}s"
ts "GO: transfer sets '$TRANSFER_SETS', re-evaluate 4k CNN in the same batch $REEVAL_4K_CONV, chunks $CHUNK140 / $CHUNK280, OVERRIDE_CAP $OVERRIDE_CAP"
[ "$REEVAL_4K_CONV" = 1 ] || ts "WARNING: REEVAL_4K_CONV=0: the DATA HELPS verdict will be NOT EVALUABLE (it needs same-batch 4k CNN rows)"

# ---- cost re-check before any (further) GPU work
SKIP=""
for RT in $RUNGS; do R=${RT%:*}
    [ -s "$CK/full/rung${RT/:/_t}/summary.json" ] && SKIP="$SKIP train$R"
    grep -q "^DONE" "$L/eval_$R.log" 2>/dev/null && SKIP="$SKIP eval$R"
done
"${PROJ[@]}" --transfer_sets "$TRANSFER_SETS" --skip "$SKIP" --out "$RES/go_projection.json" > "$RES/go_projection.txt" 2>&1 9>&-; grc=$?
cat "$RES/go_projection.txt"
if [ $grc = 1 ]; then
    [ "$OVERRIDE_CAP" = 1 ] || fail "remaining work does not fit before the hard stop (see $RES/go_projection.txt); GO with OVERRIDE_CAP=1 only on the user's word"
    ts "!!! OVERRIDE_CAP=1: continuing although the projection is over (the hard stop still applies)"
elif [ $grc != 0 ]; then
    [ "$OVERRIDE_CAP" = 1 ] || fail "PROJECTION ERROR (exit $grc, not a cost verdict; see $RES/go_projection.txt): fix it, or GO with OVERRIDE_CAP=1 on the user's word"
    ts "!!! PROJECTION ERROR (exit $grc) and OVERRIDE_CAP=1: continuing without a projection (the hard stop still applies)"
fi

# ---- per rung: training (resumes from resume.pt) -> best-val selection -> main evaluation (19 rows, one batch)
EV="python scripts/40_eval_transfer.py --n 2000 --fast 1 --fast_check 10"
for RT in $RUNGS; do
    R=${RT%:*}; OD="$CK/full/rung${RT/:/_t}"
    if [ ! -s "$OD/summary.json" ]; then
        # shellcheck disable=SC2086
        step train_$R $T89 --rung "$R" --arms $ARMS --chunk "$(chunk "$R")" --val_every 200 --ref_ckpts "$(A4K "$R")" "$(C4K "$R")" \
            --out "$CK/full" || fail "training rung $R"
    fi
    step select_$R python scripts/90_refiner3_tools.py select --dir "$OD" || fail "select rung $R"
    mkdir -p "$RES/train/rung${RT/:/_t}/best"
    cp "$OD"/summary.json "$OD"/train_log.jsonl "$OD"/val_log.jsonl "$RES/train/rung${RT/:/_t}/"
    cp "$OD"/val_ref.json "$RES/train/rung${RT/:/_t}/" 2>/dev/null; cp "$OD/best/best.json" "$RES/train/rung${RT/:/_t}/best/"
    C=(); [ "$REEVAL_4K_CONV" = 1 ] && C=(--ckpt "4k=$(C4K "$R")")
    if [ "${EVAL_SPLIT:-0}" != 1 ]; then
        step eval_$R $EV --rung "$R" --out "$RES/eval/rung$R" --sets InfographicVQA DocVQA --ckpt "28k=$OD/best/*_best.pt" \
            --ckpt "28kfinal=$OD/*_final.pt" --ckpt "4k=$(A4K "$R")" "${C[@]}" || fail "main evaluation rung $R"
    else   # one job per arm family, each with the stock row and that family's 4k rows
        step eval_${R}_conv $EV --rung "$R" --out "$RES/eval/rung${R}_conv" --sets InfographicVQA DocVQA --ckpt "28k=$OD/best/conv_*_best.pt" \
            --ckpt "28kfinal=$OD/conv_*_final.pt" "${C[@]}" || fail "main evaluation rung $R (CNN job)"
        step eval_${R}_attn $EV --rung "$R" --out "$RES/eval/rung${R}_attn" --sets InfographicVQA DocVQA --ckpt "28k=$OD/best/attn_*_best.pt" \
            --ckpt "28kfinal=$OD/attn_*_final.pt" --ckpt "4k=$(A4K "$R")" || fail "main evaluation rung $R (Transformer job)"
        echo DONE >> "$L/eval_$R.log"
    fi
done

# ---- transfer evaluation (never-trained-on sets), best-val rows only
if [ -n "$TRANSFER_SETS" ]; then
    for RT in $RUNGS; do
        R=${RT%:*}; OD="$CK/full/rung${RT/:/_t}"
        # shellcheck disable=SC2086
        step transfer_$R $EV --rung "$R" --out "$RES/transfer/rung$R" --sets $TRANSFER_SETS --ckpt "28k=$OD/best/*_best.pt" \
            || ts "transfer rung $R failed (main results unaffected)"
    done
fi
step summary python scripts/91_refiner3_summary.py --root "$RES" --run2 outputs/results/refiner_run2
step figure python scripts/92_refiner3_figures.py --root "$RES" --out "$RES/refiner3_curves.png"
ts "REFINER3 DONE"
