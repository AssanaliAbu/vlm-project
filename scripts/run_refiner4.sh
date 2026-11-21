#!/usr/bin/env bash
# Refiner run 4 (rule: notes/decisions.md, "Refiner run 4 rule (coordinator): train to convergence", 2026-11-21). ONE rung per
# launch, ONE pipeline per pod, resume-safe (re-run the same command after a container restart: finished stages are skipped,
# training resumes from its resume.pt, evaluations resume from their prediction files). Derived from run_refiner3.sh (same
# safety features: commit stamp check, lock, persistent hard-stop timer, GO parsed against an allow-list, projection that
# refuses when over, NOSTOP, stop retries).
#
# Procedure (both sides): phase one = one cosine pass (the original recipe), phase two = continuation at CONT_LR with halving
# on plateau until the held-out loss stops improving (scripts/89 --schedule plateau). The 28k side's phase one IS run 3: its
# resume.pt / logs / best checkpoints are read-only inputs ($R3/rung{R}_t{4R}). The 4k side's phase one is run here (scripts/89
# cosine path, first 4,000 rows, warm-up 20 steps), then continued the same way, capped at the same number of continuation steps.
#
#   commit check -> setup -> data (06 base mix + 43 28k mix, sha-checked; 88 split with run 3's arguments; train / held-out sha256
#   must equal run 3's) -> run-3 inputs verified (SHA256SUMS) or sha-recorded -> [CPU, background] preflight (93 rows) + evalmap
#   -> selftest (GPU: phase one -> continuation with a forced halving / stop, interrupted inside a continuation pass and resumed
#   (state hash), uninterrupted reference, 95 resume_check; 4k two-phase mode; 95 selftest_check; 19-row evaluation smoke)
#   -> dry run (1,000-row cosine phase one + continuation; for the 28k side a 25-step continuation from run 3's real resume.pt
#   with the full held-out start check; dry evaluation timing with 19 / 13 rows; 95 project, worst and typical case)
#   -> [MODE=full] WAIT for $RES/GO -> re-projection (worst case must fit the hard stop unless GO has OVERRIDE_CAP=1)
#   -> PART 28k: continuation of run 3 -> select (95) ; PART 4k: phase one (cosine) -> select (90) -> continuation -> select (95);
#   every continuation is capped at CAP_PASSES passes of the 28k file (int(CAP_PASSES x 3,407) steps at rung 140) and ends early
#   by the time guard if the evaluation would otherwise not fit before the hard stop (arms -> "NOT CONVERGED at time cap")
#   -> main evaluation (scripts/40, one batch of 19 rows): PART=28k: stock, 28k converged x 6 (28kc), run 3 one pass x 6 (28k1p),
#   the old 4k one-pass finals x 6 (4k1p: run-2 Run A CNN + run-1 Transformer, the twelve files of run 3's ref4k_sha256.txt);
#   PART=4k / both: stock, 28kc x 6, 4k converged x 6 (4kc), 28k1p x 6. Rows of a family that is not on the pod are left out
#   and listed in $RES/missing_rows.txt -> transfer evaluation (PART=28k: stock, 28kc, 28k1p; else stock, 28kc, 4kc)
#   -> summary (96) + figure (97) -> REFINER4 DONE.
#
# Launch parameters (environment): GIT_COMMIT (required), RUNG = 140 | 280 (required), PART = 28k | 4k | both (required),
#   CAP_USD (hard stop, required: no default, it must be the user's number), CAP_PASSES (continuation cap in 28k passes, float,
#   default 3), PRICE (default 0.72), CONT_LR (default 3e-4), MODE = selftest | dry | full (default full), GO_WAIT (s, default
#   10800), RUN_START_EPOCH (reused pod, see below), R3 (default /workspace/ckpt_r3/full: run 3's checkpoint folder layout,
#   rung{R}_t{4R}/{resume.pt, train_log.jsonl, val_log.jsonl, summary.json, best/best.json, best/*_best.pt}; verified against
#   rung{R}_t{4R}/SHA256SUMS (fresh pod: uploaded with the files by stage_r3) or against R3_SUMS (run 3's own pod: the laptop's
#   stage_r3 SHA256SUMS, uploaded alone); without either the sha256 are recorded (loudly) on the first start; every later start
#   and the end of training verify against that record), REF4K (default /workspace/ckpt_4k, PART=28k: the twelve 4k files in
#   run 3's layout, verified against outputs/results/refiner_run3/ref4k_sha256.txt), OTHER (default /workspace/r4_other: best
#   checkpoints of the family that is not trained on this pod, OTHER/{28kc,4kc}/rung{R}/*_best.pt + OTHER/SHA256SUMS), NO_STOP=1.
# GO file: KEY=VALUE lines, keys TRANSFER_SETS (subset of OCRBench AI2D MMStar POPE ChartQA TextVQA, may be empty),
#   CHUNK (1..12), OVERRIDE_CAP (0|1; only on the user's word). Anything else -> renamed GO.bad_<epoch>; never sourced.
# Stops: exit trap stops the pod STOP_GRACE (900) s after the pipeline ends unless $RES/NOSTOP exists; HARD STOP at the
#   absolute deadline billed start + CAP_USD / PRICE h - 30 min, written on the first start, enforced by a detached timer
#   (`pgrep -af refiner4-hard-stop-timer-rung<R>`, one per rung, its deadline as its last argument; a live timer whose deadline
#   differs from the deadline file is killed and replaced, loudly) that survives relaunches; every stop is retried and logged.
# Every start writes "REFINER4 LAUNCH <id>" to the log; the watcher (watch_refiner4.sh) counts a DONE line only after the
#   last LAUNCH line, so a relaunch is never mistaken for the end.
#
# OPERATOR NOTES
#   * New pod: on the laptop `python3 scripts/95_refiner4_tools.py stage_r3 --ckdir outputs/ckpt_refiner3/full/rung140_t560
#     --resdir outputs/results/refiner_run3/train/rung140_t560 --out /tmp/r3_in/rung140_t560` (verifies the resume.pt hash, writes
#     SHA256SUMS), upload /tmp/r3_in to /workspace/r3_in, launch with R3=/workspace/r3_in. PART=28k also needs the twelve 4k files
#     under /workspace/ckpt_4k/outputs/... (as run 3).
#   * Run 3's own pod (its /workspace still holds /workspace/ckpt_r3/full and /workspace/ckpt_4k): only after run 3's pipeline
#     printed REFINER3 DONE; touch /workspace/results_r3/NOSTOP, `pkill -f run_refiner3.sh`, `pkill -f refiner3-hard-stop-timer`
#     (run 3's timer would otherwise stop the pod at run 3's deadline), check nvidia-smi shows no python job; upload the laptop's
#     stage_r3 SHA256SUMS as /workspace/r3_SHA256SUMS and launch with R3_SUMS=/workspace/r3_SHA256SUMS RUN_START_EPOCH=$(date +%s).
#   * A second rung on the same pod (after the first rung's pipeline ended): touch the first rung's NOSTOP, `pkill -f
#     refiner4-hard-stop-timer-rung<first>` (it would stop the pod at the first rung's deadline), launch with
#     RUN_START_EPOCH=$(date +%s) (the money before belongs to the first rung's entry).
#   * Relaunch: touch $RES/NOSTOP; pkill -f run_refiner4.sh; pkill -f 'scripts/(89|40|93)_'; wait for no python job; rm $RES/NOSTOP;
#     start the launch command again (same GIT_COMMIT, tree, RUNG, PART, CAP_USD, CAP_PASSES, CONT_LR). The deadline is NOT reset.
#   mkdir -p /workspace/results_r4_rung140/logs
#   GIT_COMMIT=<hash> RUNG=140 PART=28k CAP_PASSES=3 CAP_USD=10 R3=/workspace/r3_in MODE=full nohup bash scripts/run_refiner4.sh \
#       >> /workspace/results_r4_rung140/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}" "${RUNG:?RUNG=140|280}" "${PART:?PART=28k|4k|both}" "${CAP_USD:?CAP_USD = the hard stop in dollars, the users number}"
MODE=${MODE:-full}
case "$MODE" in selftest|dry|full) ;; *) echo "MODE must be selftest, dry or full"; exit 2;; esac
case "$RUNG" in 140|280) ;; *) echo "RUNG must be 140 or 280"; exit 2;; esac
case "$PART" in 28k|4k|both) ;; *) echo "PART must be 28k, 4k or both"; exit 2;; esac
PRICE=${PRICE:-0.72}; CONT_LR=${CONT_LR:-3e-4}; CAP_PASSES=${CAP_PASSES:-3}
python3 -c "import sys; v=[float(x) for x in sys.argv[1:]]; assert v[0] > 0 and v[1] > 0 and 0 < v[2] < 1e-2 and 0 < v[3] <= 10" "$CAP_USD" "$PRICE" "$CONT_LR" "$CAP_PASSES" \
    || { echo "CAP_USD / PRICE / CONT_LR / CAP_PASSES not valid numbers"; exit 2; }
R=$RUNG; T=$(( 4 * RUNG )); RT="rung${R}_t${T}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_r4_rung$R}; CK=${CK:-/workspace/ckpt_r4_rung$R}; D=${DATA:-/root/local/data}
R3=${R3:-/workspace/ckpt_r3/full}; OTHER=${OTHER:-/workspace/r4_other}; R3IN=$R3/$RT; REF4K=${REF4K:-/workspace/ckpt_4k}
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
    ts "refiner-4 pipeline (MODE=$MODE, RUNG=$R, PART=$PART) exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    ts "stopping the pod"; stop_retry "pipeline end (exit $code)"
}
timer_pid() { pgrep -f "refiner4-hard-stop-[t]imer-rung$RUNG [0-9]+\$" | head -1; }
timer_deadline() { ps -o args= -p "$1" 2>/dev/null | awk '{print $NF}'; }   # the timer carries its deadline as its last argument
start_timer() {
    local t td; t=$(timer_pid)
    [ -s "$RES/deadline_epoch" ] || return 1
    if [ -n "$t" ]; then
        td=$(timer_deadline "$t")
        if [ "$td" = "$(cat "$RES/deadline_epoch")" ]; then ts "hard-stop timer already alive (pid $t, deadline $td = the deadline file)"; return 0; fi
        ts "!!!!! a hard-stop timer (pid $t) is alive with deadline '$td', the deadline file says $(cat "$RES/deadline_epoch"): killing it and starting one for the current deadline !!!!!"
        kill "$t" 2>/dev/null; sleep 1; [ -z "$(timer_pid)" ] || { ts "could not kill the stale timer $t"; return 1; }
    fi
    export -f podenv stop_retry; export L CAP_USD RES
    nohup setsid bash -c 'left=$(( $1 - $(date +%s) )); [ "$left" -gt 0 ] && sleep "$left"
        echo "[$(date -u +%FT%TZ)] HARD STOP (\$$CAP_USD cap, deadline $1)" >> "$L/safety.log"; stop_retry "hard stop"' \
        "refiner4-hard-stop-timer-rung$RUNG" "$(cat "$RES/deadline_epoch")" > /dev/null 2>&1 9>&- < /dev/null &
    sleep 1; t=$(timer_pid)
    [ -n "$t" ] && ts "hard-stop timer started (pid $t, deadline $(date -u -d @"$(cat "$RES/deadline_epoch")" +%FT%TZ))"
    [ -n "$t" ]
}
if [ "${R4_TIMER_TEST:-0}" = 1 ]; then start_timer; echo "start_timer rc $?"; exit 0; fi   # CPU test hook (tests/refiner4)
LOCK=/tmp/refiner4_pipeline.lock
exec 9> "$LOCK"
if ! flock -n 9; then
    ts "REFUSED: another run_refiner4.sh holds $LOCK (pid(s) $(pgrep -f '[r]un_refiner4.sh' | tr '\n' ' ')); this instance exits without stopping the pod"
    if start_timer; then ts "the hard-stop timer is alive; nothing else changed"
    else ts "!!!!! no deadline file yet ($RES/deadline_epoch): the running instance starts the timer itself; check $L/pipeline.log !!!!!"; fi
    exit 2
fi
LAUNCH_ID="$(date +%s)-$$"
echo "REFINER4 LAUNCH $LAUNCH_ID (GIT_COMMIT $GIT_COMMIT, MODE $MODE, RUNG $R, PART $PART, CAP_USD $CAP_USD, CAP_PASSES $CAP_PASSES, CONT_LR $CONT_LR)"
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; trap 'exit 143' TERM INT HUP; fi
cd "$(dirname "$0")/.."

# ---- commit check: the tree must be the git archive of GIT_COMMIT
SHIPPED=$(cat scripts/.archive_commit 2>/dev/null | tr -d '[:space:]')
case "$SHIPPED" in
    "$GIT_COMMIT"*) ;;
    '$Format'*|'') [ "${ALLOW_UNARCHIVED:-0}" = 1 ] || { ts "code tree is not a git archive (scripts/.archive_commit '$SHIPPED'); set ALLOW_UNARCHIVED=1 to accept"; exit 2; } ;;
    *) ts "GIT_COMMIT $GIT_COMMIT does not match the shipped tree $SHIPPED"; exit 2 ;;
esac

# ---- hard stop (absolute deadline, survives restarts). RUN_START_EPOCH is validated only on the first start (a relaunch more
# than 24 h later must not fail on it: the persisted anchor is used then).
CAP_S=$(python3 -c "print(int($CAP_USD / $PRICE * 3600))")
NOW=$(date +%s)
if [ ! -s "$RES/deadline_epoch" ]; then
    if [ -n "${RUN_START_EPOCH:-}" ]; then
        [[ "$RUN_START_EPOCH" =~ ^[0-9]+$ ]] || { ts "RUN_START_EPOCH '$RUN_START_EPOCH' is not an integer epoch"; exit 2; }
        [ "$RUN_START_EPOCH" -le "$NOW" ] || { ts "RUN_START_EPOCH $RUN_START_EPOCH is in the future"; exit 2; }
        [ "$RUN_START_EPOCH" -ge $(( NOW - 86400 )) ] || { ts "RUN_START_EPOCH $RUN_START_EPOCH is more than 24 h in the past"; exit 2; }
        BS=$RUN_START_EPOCH
        WHY="RUN_START_EPOCH $BS ($(date -u -d @"$BS" +%FT%TZ)): reused pod, money before it belongs to the other experiment's budget entry"
    else
        ET=$(ps -o etimes= -p 1 2>/dev/null | tr -d ' '); ET=${ET:-0}
        [ "$ET" -gt 0 ] 2>/dev/null || { ET=0; ts "!!!!! WARNING: container start time unreadable: the billed start is anchored at NOW - ${PRE_POD_S:-600}s, so pod time before this pipeline is NOT counted !!!!!"; }
        BS=$(( NOW - ET - ${PRE_POD_S:-600} ))
        WHY="container start: now $NOW - container uptime ${ET}s - PRE_POD_S ${PRE_POD_S:-600}s (RUN_START_EPOCH not set: fresh pod assumed)"
    fi
    echo "$BS" > "$RES/billed_start_epoch"; echo $(( BS + CAP_S - 1800 )) > "$RES/deadline_epoch"; echo "$WHY" > "$RES/anchor_reason.txt"
    echo "$CAP_USD $PRICE" > "$RES/cap_price.txt"
    ts "billed-start anchor = $BS ($(date -u -d @"$BS" +%FT%TZ)), chosen now from $WHY"
else
    BS=$(cat "$RES/billed_start_epoch")
    ts "billed-start anchor = $BS ($(date -u -d @"$BS" +%FT%TZ)), persisted on the first start: $(cat "$RES/anchor_reason.txt" 2>/dev/null || echo 'reason not recorded')"
    [ -n "${RUN_START_EPOCH:-}" ] && [ "$RUN_START_EPOCH" != "$BS" ] && ts "!!!!! RUN_START_EPOCH=$RUN_START_EPOCH differs from the persisted anchor $BS: IGNORED !!!!!"
    [ "$(cat "$RES/cap_price.txt" 2>/dev/null)" = "$CAP_USD $PRICE" ] || ts "!!!!! CAP_USD / PRICE differ from the first start ($(cat "$RES/cap_price.txt" 2>/dev/null)): the persisted deadline is kept !!!!!"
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
ts "code at $(pwd), commit $GIT_COMMIT (shipped $SHIPPED), MODE $MODE, RUNG $R, PART $PART, CONT_LR $CONT_LR; CPU threads $TH; results $RES;" \
   "checkpoints $CK; hard stop in ${LEFT}s ($(date -u -d @"$(cat "$RES/deadline_epoch")" +%FT%TZ))"
fail() { ts "FAILED: $1"; ts "REFINER4 DONE (FAILED)"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" >> "$L/$name.log" 2>&1 9>&-; local rc=$?; ts "$name exit code $rc"; return $rc; }
ARMS="conv:0 conv:1 conv:2 attn:0 attn:1 attn:2"
CHUNK=${CHUNK:-$([ "$R" = 140 ] && echo 6 || echo 3)}
need28() { [ "$PART" = 28k ] || [ "$PART" = both ]; }
need4() { [ "$PART" = 4k ] || [ "$PART" = both ]; }
R3_TRAIN_SHA=11658c4f309c5b5f94d5fedbe5df96b2185d5e6b600d5e80716b92537bfa59c6   # run 3's split (split_report.json of run 3)
R3_VAL_SHA=89d757aeadb6a3d2f9c1562258f8eea61d7b8f095981cc3b105d6ec8e0f65b9a

# ---- setup (idempotent)
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets==5.2.0 pillow safetensors numpy matplotlib > "$L/pip.log" 2>&1 9>&- || fail "pip"
python -c "import torch, torchvision, transformers, datasets, numpy; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, 'numpy', numpy.__version__, torch.cuda.get_device_name(0))" | tee -a "$L/env.log"
sha256sum "$(python -c 'import transformers.models.gemma4.modeling_gemma4 as m; print(m.__file__)')" >> "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; df -h /root /workspace >> "$L/env.log"
if ! grep -q "model download exit 0" "$L/model_dl.log" 2>/dev/null; then
    ( exec 9>&-; hf download google/gemma-4-E4B-it > "$L/model_dl.log" 2>&1; echo "model download exit $?" >> "$L/model_dl.log" ) &
    DL=$!
else DL=""; fi

# ---- data: base mix (06) -> 28k mix (43) -> split (88, run 3's arguments); train / held-out sha256 must equal run 3's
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
[ "$got" = 6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf ] || fail "28k mix sha256 $got differs from Run B's 6fcbeda2..."
mkdir -p "$RES/split"; cp "$D/mix_32k/dedup_report.json" "$RES/split/mix_32k_dedup_report.json"
if ! python -c "import json, sys; sys.exit(0 if 'near_bits' in json.load(open('$D/r3_split/split_report.json')) else 1)" 2>/dev/null; then
    [ -e "$D/r3_split" ] && { ts "existing split has no near-duplicate fields: rebuilding"; mv "$D/r3_split" "$D/r3_split_old_$(date +%s)"; }
    step split python scripts/88_refiner3_split.py --mix "$D/mix_32k" --out "$D/r3_split" --n_val 1000 --seed 0 --near 4 \
        --hashes outputs/results/refiner_run2/dedup/hash_*.json || fail "88"
fi
cp "$D/r3_split/split_report.json" "$RES/split/"
python - "$D/r3_split" "$R3_TRAIN_SHA" "$R3_VAL_SHA" <<'EOF' || fail "split differs from run 3's"
import hashlib, json, os, sys
d, tr, va = sys.argv[1:]
rep = json.load(open(os.path.join(d, "split_report.json")))
got = {k: hashlib.sha256(open(os.path.join(d, f"{k}.jsonl"), "rb").read()).hexdigest() for k in ("train", "val")}
assert got["train"] == rep["train_sha256"] == tr and got["val"] == rep["val_sha256"] == va, (got, tr, va)
p = "outputs/results/refiner_run3/split/split_report.json"   # in the tree only if it was committed
if os.path.exists(p):
    r3 = json.load(open(p)); assert r3["train_sha256"] == tr and r3["val_sha256"] == va, "run 3's recorded split differs"
print(f"split = run 3's: train {tr[:16]}, held-out {va[:16]}")
EOF
if [ -n "$DL" ]; then wait "$DL"; fi
grep -q "model download exit 0" "$L/model_dl.log" || fail "model download"

# ---- run-3 inputs (read only) and the other family's uploaded checkpoints
mkdir -p "$RES/inputs"
if need28 || [ -d "$R3IN" ]; then
    if [ -d "$R3IN" ]; then
        SUMS=""
        if [ -s "$R3IN/SHA256SUMS" ]; then SUMS=$R3IN/SHA256SUMS                       # fresh pod: uploaded with the files (stage_r3)
        elif [ -n "${R3_SUMS:-}" ]; then [ -s "$R3_SUMS" ] || fail "R3_SUMS=$R3_SUMS missing"; SUMS=$R3_SUMS; fi   # run 3's own pod: the laptop's stage_r3 file
        if [ -n "$SUMS" ]; then
            ( cd "$R3IN" && sha256sum -c "$SUMS" ) > "$RES/inputs/r3_check.txt" 2>&1 || fail "run-3 inputs under $R3IN do not match $SUMS"
            ts "run-3 inputs verified against $SUMS"
        fi
        if [ ! -s "$RES/inputs/r3_sha256.txt" ]; then   # recorded once (first start); later starts verify against the record
            if [ -n "$SUMS" ]; then cp "$SUMS" "$RES/inputs/r3_sha256.txt"
            else
                ts "!!! run-3 inputs NOT verified against a laptop SHA256SUMS (none supplied): recording their sha256 now"
                ( cd "$R3IN" && sha256sum resume.pt train_log.jsonl val_log.jsonl summary.json best/best.json best/*_best.pt ) > "$RES/inputs/r3_sha256.txt.tmp" 2>&1 \
                    && mv "$RES/inputs/r3_sha256.txt.tmp" "$RES/inputs/r3_sha256.txt" || { rm -f "$RES/inputs/r3_sha256.txt.tmp"; need28 && fail "run-3 files missing under $R3IN"; }
            fi
        fi
        if [ -s "$RES/inputs/r3_sha256.txt" ]; then
            ( cd "$R3IN" && sha256sum -c --quiet "$RES/inputs/r3_sha256.txt" ) > /dev/null 2>&1 || fail "run-3 inputs under $R3IN changed since they were recorded"
        fi
        ts "run-3 inputs under $R3IN: $(wc -l < "$RES/inputs/r3_sha256.txt") files, sha256 in $RES/inputs/r3_sha256.txt"
    else
        fail "PART $PART needs run 3's files under $R3IN"
    fi
fi
r3_unchanged() { [ ! -s "$RES/inputs/r3_sha256.txt" ] || ( cd "$R3IN" && sha256sum -c --quiet "$RES/inputs/r3_sha256.txt" ) > /dev/null 2>&1; }
if [ -s "$OTHER/SHA256SUMS" ]; then
    ( cd "$OTHER" && sha256sum -c SHA256SUMS ) > "$RES/inputs/other_check.txt" 2>&1 || fail "uploaded checkpoints under $OTHER do not match SHA256SUMS"
    cp "$OTHER/SHA256SUMS" "$RES/inputs/other_sha256.txt"; ts "other family's checkpoints under $OTHER verified"
elif [ -d "$OTHER" ]; then fail "$OTHER exists without SHA256SUMS (uploads must be sha-verified)"; fi
# PART=28k: the old 4k one-pass finals (run-2 Run A CNN, run-1 Transformer), the same twelve sha-verified files as run 3
A4K() { echo "$REF4K/outputs/ckpt_refiner/rung$1/attn_[012]_final.pt"; }
C4K() { echo "$REF4K/outputs/ckpt_refiner2/runA/rung$1_t$(( 4 * $1 ))/conv_[012]_final.pt"; }
if [ "$PART" = 28k ]; then
    ( cd "$REF4K" && sha256sum -c "$OLDPWD/outputs/results/refiner_run3/ref4k_sha256.txt" ) > "$RES/inputs/ref4k_check.txt" 2>&1 \
        || fail "4k one-pass checkpoints missing or changed under $REF4K (outputs/results/refiner_run3/ref4k_sha256.txt)"
    ts "4k one-pass checkpoints under $REF4K verified (12 files)"
fi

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
T89="python scripts/89_train_refiners3.py --mix $D/mix_32k --split $D/r3_split --threads $TH --rung $R --arms $ARMS"
CONT="--schedule plateau --cont_lr $CONT_LR"
steps_of() { python -c "import json, sys; print(json.load(open(sys.argv[1]))['steps'])" "$1"; }

# ---- selftest (GPU, at this rung): continuation load (hash), halving, stop while others continue, resume inside a
# continuation pass, 4k two-phase mode, 19-row evaluation smoke
if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    S=$CK/selftest; rm -rf "$S" "$RES/selftest"; mkdir -p "$S"
    ST="--chunk $CHUNK --val_n 8 --val_every 2"
    FORCE="--cont_ramp 2 --plateau_patience 1 --plateau_rel -1 --plateau_rel_arm conv:0=0.99 attn:0=0.99"
    # shellcheck disable=SC2086
    step selftest_p1 $T89 $ST --max_train 32 --check_cache 1 --out "$S/p1" || fail "selftest phase one"
    S0=$(steps_of "$S/p1/$RT/summary.json"); SP=$S0
    [ "$SP" -ge 3 ] || fail "selftest phase one has $SP steps per pass (< 3)"
    FORCE="$FORCE --max_steps $(( 4 * SP + 1 ))"   # four passes plus one step: the cap point is off the 2-step grid (rule-free point)
    # shellcheck disable=SC2086
    step selftest_a1 $T89 $ST --max_train 32 $CONT $FORCE --init_from "$S/p1/$RT/resume.pt" --out "$S/a" --stop_after_steps $(( S0 + SP + 2 )); rc=$?
    [ $rc = 3 ] || fail "selftest a1: expected exit code 3 (stop inside continuation pass 3), got $rc"
    # shellcheck disable=SC2086
    step selftest_a2 $T89 $ST --max_train 32 $CONT $FORCE --init_from "$S/p1/$RT/resume.pt" --out "$S/a" || fail "selftest a2 (resume)"
    # shellcheck disable=SC2086
    step selftest_b $T89 $ST --max_train 32 $CONT $FORCE --init_from "$S/p1/$RT/resume.pt" --out "$S/b" || fail "selftest b (reference)"
    step selftest_resume python scripts/95_refiner4_tools.py resume_check --a "$S/a/$RT" --b "$S/b/$RT" --init "$S/p1/$RT/resume.pt" || fail "resume check"
    # 4k two-phase mode: phase one (cosine, first 17 rows) -> continuation with the full-file step cap rule
    # shellcheck disable=SC2086
    step selftest_c1 $T89 $ST --max_train 17 --out "$S/c1" || fail "selftest c1 (4k phase one)"
    # shellcheck disable=SC2086
    step selftest_c2 $T89 $ST --max_train 17 $CONT --init_from "$S/c1/$RT/resume.pt" --max_epochs 0 --step_cap_full_epochs 0.003 --out "$S/c2" || fail "selftest c2 (4k continuation)"
    step selftest_check python scripts/95_refiner4_tools.py selftest_check --a "$S/a/$RT" --c "$S/c2/$RT" --c_p1 "$S/c1/$RT" --c_full_epochs 0.003 || fail "selftest check"
    step selftest_select1 python scripts/90_refiner3_tools.py select --dir "$S/c1/$RT" || fail "select (phase one)"
    step selftest_select2 python scripts/95_refiner4_tools.py select --dir "$S/c2/$RT" --phase1 "$S/c1/$RT" || fail "select (continuation)"
    step selftest_eval python scripts/40_eval_transfer.py --rung "$R" --out "$RES/selftest/eval" --n 3 --fast 1 --fast_check 3 \
        --sets InfographicVQA DocVQA OCRBench --ckpt "28kc=$S/c2/$RT/best/*_best.pt" --ckpt "4kc=$S/c2/$RT/*_final.pt" \
        --ckpt "28k1p=$S/c1/$RT/best/*_best.pt" || fail "eval smoke (19 rows)"
    for f in selftest_p1 selftest_a1 selftest_a2 selftest_b selftest_c1 selftest_c2; do
        grep -h "\[rule 1\]\|\[rule 2\]\|\[suffix check\]\|\[cache check\]\|\[resume\]\|\[init\]\|\[start check\]\|\[HALVE\]\|\[STOP\]" "$L/$f.log" | sed "s/^/$f: /" >> "$L/selftest.log"
    done
    grep -h "PASSED\|resume inside\|forced arms\|4k two-phase" "$L/selftest_resume.log" "$L/selftest_check.log" >> "$L/selftest.log"
    mkdir -p "$RES/selftest"; cp "$S/a/$RT/summary.json" "$RES/selftest/summary_a.json"; cp "$S/c2/$RT/summary.json" "$RES/selftest/summary_c2.json"
    echo "SELFTEST PASSED" >> "$L/selftest.log"; ts "SELFTEST PASSED"
fi
if [ -n "$PF" ]; then wait "$PF"; fi
grep -q "PREFLIGHT PASSED" "$L/preflight.log" || fail "preflight (see $L/preflight.log and $RES/split/preflight.json)"
if [ -n "$EM" ]; then wait "$EM" || ts "WARNING: evalmap failed; the summary's near-duplicate sensitivity line will be missing"; fi
[ "$MODE" = selftest ] && { ts "REFINER4 DONE"; exit 0; }

# ---- dry run: 1,000-row cosine phase one (speed, validation pass times) -> 25-step continuation from it; for the 28k side a
# 25-step continuation from run 3's real resume.pt (hash, fingerprint, full held-out start check); evaluation timing
DRY=$CK/dry
if [ ! -s "$DRY/p1/$RT/summary.json" ]; then
    # shellcheck disable=SC2086
    step dry_p1 $T89 --chunk "$CHUNK" --max_train 1000 --val_n 250 --val_every 100000 --resume 0 --out "$DRY/p1" || fail "dry phase one"
fi
step dry_select python scripts/90_refiner3_tools.py select --dir "$DRY/p1/$RT" || fail "dry select"
if [ ! -s "$DRY/cont/$RT/summary.json" ]; then
    # shellcheck disable=SC2086
    step dry_cont $T89 --chunk "$CHUNK" --max_train 1000 --val_n 250 $CONT --init_from "$DRY/p1/$RT/resume.pt" --max_steps 25 \
        --val_every 100000 --resume 0 --out "$DRY/cont" || fail "dry continuation"
fi
DRYC=""
if need28; then
    if [ ! -s "$DRY/r3cont/$RT/summary.json" ]; then
        # shellcheck disable=SC2086
        step dry_r3cont $T89 --chunk "$CHUNK" $CONT --init_from "$R3IN/resume.pt" --max_steps 25 --val_every 100000 --resume 0 \
            --out "$DRY/r3cont" || fail "dry continuation from run 3's resume.pt (hash / fingerprint / start check)"
    fi
    DRYC="--dry_cont $DRY/r3cont/$RT"
    ts "continuation-start check on run 3's resume.pt (full held-out set): max relative difference $(python -c "import json, sys; print(json.load(open(sys.argv[1]))['checks']['continuation_start']['max_rel_diff'])" "$DRY/r3cont/$RT/summary.json") (tolerance 0.02)"
    r3_unchanged || fail "run 3's files changed during the dry run"
fi
if [ "$PART" = 28k ]; then   # 19 rows: stock, 28kc, 28k1p, 4k1p (the real 4k files); transfer 13 rows: stock, 28kc, 28k1p
    DMAIN=(--ckpt "28kc=$DRY/p1/$RT/best/*_best.pt" --ckpt "28k1p=$DRY/p1/$RT/*_final.pt" --ckpt "4k1p=$(A4K "$R")" --ckpt "4k1p=$(C4K "$R")")
    DTR=(--ckpt "28kc=$DRY/p1/$RT/best/*_best.pt" --ckpt "28k1p=$DRY/p1/$RT/*_final.pt")
else                         # 19 rows: stock, 28kc, 4kc, 28k1p; transfer 13 rows: stock, 28kc, 4kc
    DMAIN=(--ckpt "28kc=$DRY/p1/$RT/best/*_best.pt" --ckpt "4kc=$DRY/p1/$RT/best/*_best.pt" --ckpt "28k1p=$DRY/p1/$RT/*_final.pt")
    DTR=(--ckpt "28kc=$DRY/p1/$RT/best/*_best.pt" --ckpt "4kc=$DRY/p1/$RT/*_final.pt")
fi
if ! grep -q "^DONE" "$L/dry_main.log" 2>/dev/null; then
    rm -rf -- "$RES/dry/main"; rm -f -- "$RES/dry/time_main.jsonl"; mkdir -p "$RES/dry"
    step dry_main python scripts/40_eval_transfer.py --rung "$R" --out "$RES/dry/main" --time_log "$RES/dry/time_main.jsonl" --n 40 --fast 1 \
        --fast_check 0 --sets InfographicVQA DocVQA "${DMAIN[@]}" || fail "dry main evaluation (19 rows)"
fi
if ! grep -q "^DONE" "$L/dry_transfer.log" 2>/dev/null; then
    rm -rf -- "$RES/dry/transfer"; rm -f -- "$RES/dry/time_transfer.jsonl"; mkdir -p "$RES/dry"
    step dry_transfer python scripts/40_eval_transfer.py --rung "$R" --out "$RES/dry/transfer" --time_log "$RES/dry/time_transfer.jsonl" --n 30 \
        --fast 1 --fast_check 0 --sets OCRBench AI2D MMStar POPE "${DTR[@]}" || fail "dry transfer evaluation (13 rows)"
fi
for x in p1 cont r3cont; do [ -s "$DRY/$x/$RT/summary.json" ] && cp "$DRY/$x/$RT/summary.json" "$RES/dry/summary_$x.json"; done
# shellcheck disable=SC2206
PROJ=(python scripts/95_refiner4_tools.py project --part "$PART" --rung "$R" --dry "$DRY/p1/$RT" $DRYC --split "$D/r3_split"
      --preflight "$RES/split/preflight.json" --ck "$CK" --res "$RES" --deadline "$RES/deadline_epoch" --billed_start "$RES/billed_start_epoch"
      --price "$PRICE" --cap_passes "$CAP_PASSES" --eval_logs "main=$RES/dry/time_main.jsonl" "transfer=$RES/dry/time_transfer.jsonl")
"${PROJ[@]}" --out "$RES/dry/projection.json" > "$RES/dry/projection.txt" 2>&1 9>&-; prc=$?
cat "$RES/dry/projection.txt"
[ -s "$RES/dry/projection.json" ] && ts "continuation step cap: CAP_PASSES $CAP_PASSES x $(python -c "import json; print(json.load(open('$RES/dry/projection.json'))['steps_per_pass_28k'])") steps per 28k pass = $(python -c "import json; print(json.load(open('$RES/dry/projection.json'))['cap_steps'])") steps"
case $prc in
    0) ;;
    1) ts "!!! WORST-CASE PROJECTION OVER THE HARD STOP: see $RES/dry/projection.txt; GO will be refused unless OVERRIDE_CAP=1" ;;
    *) ts "!!! PROJECTION ERROR (exit $prc, not a cost verdict): see $RES/dry/projection.txt; GO will be refused until it runs" ;;
esac
[ "$MODE" = dry ] && { ts "REFINER4 DONE"; exit 0; }

# ---- GO (the user's yes, relayed by the operator): parsed against an allow-list, never sourced
parse_go() {
    TRANSFER_SETS="OCRBench AI2D MMStar POPE"; OVERRIDE_CAP=0; GO_ERR=""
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
            OVERRIDE_CAP) [[ "$v" =~ ^[01]$ ]] || { GO_ERR="$k must be 0 or 1, got '$v'"; return 1; }; OVERRIDE_CAP=$v ;;
            CHUNK) [[ "$v" =~ ^([1-9]|1[0-2])$ ]] || { GO_ERR="$k must be 1..12, got '$v'"; return 1; }; CHUNK=$v ;;
            *) GO_ERR="key '$k' is not allowed"; return 1 ;;
        esac
    done < "$RES/GO"
}
ts "waiting for $RES/GO"
GO_OK=0
for _ in $(seq 1 $(( ${GO_WAIT:-10800} / 15 ))); do
    if [ -f "$RES/GO" ]; then
        if parse_go; then GO_OK=1; break; fi
        BAD="$RES/GO.bad_$(date +%s)"; mv "$RES/GO" "$BAD"
        ts "!!!!! GO REJECTED: $GO_ERR (moved to $BAD); waiting for a corrected $RES/GO !!!!!"
    fi
    sleep 15
done
[ "$GO_OK" = 1 ] || fail "no valid GO within ${GO_WAIT:-10800}s"
ts "GO: transfer sets '$TRANSFER_SETS', chunk $CHUNK, OVERRIDE_CAP $OVERRIDE_CAP"

# ---- cost re-check before any (further) GPU work: the WORST case must fit before the hard stop
SKIP=""
[ -s "$CK/28k/$RT/summary.json" ] && SKIP="$SKIP train28k"
[ -s "$CK/4k_p1/$RT/summary.json" ] && SKIP="$SKIP train4k_p1"
[ -s "$CK/4k/$RT/summary.json" ] && SKIP="$SKIP train4k"
grep -q "^DONE" "$L/eval.log" 2>/dev/null && SKIP="$SKIP eval"
"${PROJ[@]}" --transfer_sets "$TRANSFER_SETS" --skip "$SKIP" --out "$RES/go_projection.json" > "$RES/go_projection.txt" 2>&1 9>&-; grc=$?
cat "$RES/go_projection.txt"
if [ $grc = 1 ]; then
    [ "$OVERRIDE_CAP" = 1 ] || fail "worst case does not fit before the hard stop (see $RES/go_projection.txt); GO with OVERRIDE_CAP=1 only on the user's word"
    ts "!!! OVERRIDE_CAP=1: continuing although the worst case is over (the hard stop still applies; training resumes from resume.pt after a relaunch)"
elif [ $grc != 0 ]; then
    [ "$OVERRIDE_CAP" = 1 ] || fail "PROJECTION ERROR (exit $grc; see $RES/go_projection.txt): fix it, or GO with OVERRIDE_CAP=1 on the user's word"
    ts "!!! PROJECTION ERROR (exit $grc) and OVERRIDE_CAP=1: continuing without a projection (the hard stop still applies)"
fi

RESERVE_S=$(python -c "import json, sys; print(int(json.load(open(sys.argv[1]))['reserve_h'] * 3600))" "$RES/go_projection.json" 2>/dev/null) \
    || { RESERVE_S=10800; ts "!!! no reserve in go_projection.json: time-guard reserve set to $RESERVE_S s (3 h)"; }
ts "time guard: the continuation ends early if now + $RESERVE_S s (evaluation reserve) + one validation pass would pass the hard stop"
GUARD="--deadline_file $RES/deadline_epoch --reserve_s $RESERVE_S"
CAPF="--max_epochs 0 --step_cap_full_epochs $CAP_PASSES"

# ---- training: 28k continuation of run 3; 4k phase one (cosine) + continuation; best-val selection over both phases
copy_train() {   # $1 family (28k|4k), $2 continuation dir, $3 phase-one dir
    local o="$RES/train/$1/$RT"; mkdir -p "$o/best" "$o/phase1"
    cp "$2"/summary.json "$2"/train_log.jsonl "$2"/val_log.jsonl "$2"/plan.json "$o/"; cp "$2/best/best.json" "$o/best/"
    cp "$3"/summary.json "$3"/train_log.jsonl "$3"/val_log.jsonl "$o/phase1/"; cp "$3/best/best.json" "$o/phase1/best.json"
}
if need28; then
    if [ ! -s "$CK/28k/$RT/summary.json" ]; then
        # shellcheck disable=SC2086
        step train_28k $T89 --chunk "$CHUNK" $CONT $CAPF $GUARD --init_from "$R3IN/resume.pt" --val_every 200 --out "$CK/28k" \
            || fail "28k continuation"
    fi
    r3_unchanged || fail "run 3's files changed during training (they are read-only inputs)"
    step select_28k python scripts/95_refiner4_tools.py select --dir "$CK/28k/$RT" --phase1 "$R3IN" || fail "select 28k"
    copy_train 28k "$CK/28k/$RT" "$R3IN"
fi
if need4; then
    if [ ! -s "$CK/4k_p1/$RT/summary.json" ]; then
        # shellcheck disable=SC2086
        step train_4k_p1 $T89 --chunk "$CHUNK" --max_train 4000 --val_every 200 --out "$CK/4k_p1" || fail "4k phase one"
    fi
    step select_4k_p1 python scripts/90_refiner3_tools.py select --dir "$CK/4k_p1/$RT" || fail "select 4k phase one"
    if [ ! -s "$CK/4k/$RT/summary.json" ]; then
        # shellcheck disable=SC2086
        step train_4k $T89 --chunk "$CHUNK" --max_train 4000 $CONT $CAPF $GUARD --init_from "$CK/4k_p1/$RT/resume.pt" \
            --val_every 200 --out "$CK/4k" || fail "4k continuation"
    fi
    step select_4k python scripts/95_refiner4_tools.py select --dir "$CK/4k/$RT" --phase1 "$CK/4k_p1/$RT" || fail "select 4k"
    copy_train 4k "$CK/4k/$RT" "$CK/4k_p1/$RT"
fi

# ---- main evaluation: one batch, stock first; a family whose six checkpoints are not on the pod is left out (listed)
six() { python - "$1" <<'EOF'
import glob, os, sys
fs = sorted(glob.glob(sys.argv[1]))
names = sorted(os.path.basename(f).split("_best.pt")[0] for f in fs)
sys.exit(0 if names == sorted(f"{a}_{s}" for a in ("conv", "attn") for s in (0, 1, 2)) else 1)
EOF
}
C28=$CK/28k/$RT/best/*_best.pt; need28 || C28="$OTHER/28kc/rung$R/*_best.pt"
C4=$CK/4k/$RT/best/*_best.pt;   need4 || C4="$OTHER/4kc/rung$R/*_best.pt"
C1P="$R3IN/best/*_best.pt"
EVR=(); TRR=(); : > "$RES/missing_rows.txt"
if six "$C28"; then EVR+=(--ckpt "28kc=$C28"); TRR+=(--ckpt "28kc=$C28"); else echo "28kc (28k converged): no six checkpoints at $C28" >> "$RES/missing_rows.txt"; fi
if [ "$PART" != 28k ]; then
    if six "$C4"; then EVR+=(--ckpt "4kc=$C4"); TRR+=(--ckpt "4kc=$C4"); else echo "4kc (4k converged): no six checkpoints at $C4" >> "$RES/missing_rows.txt"; fi
fi
if six "$C1P"; then EVR+=(--ckpt "28k1p=$C1P"); [ "$PART" = 28k ] && TRR+=(--ckpt "28k1p=$C1P")
else echo "28k1p (run 3 one pass, best-val): no six checkpoints at $C1P" >> "$RES/missing_rows.txt"; fi
if [ "$PART" = 28k ]; then EVR+=(--ckpt "4k1p=$(A4K "$R")" --ckpt "4k1p=$(C4K "$R")"); fi   # verified at the start (12 files)
[ -s "$RES/missing_rows.txt" ] && { ts "!!! evaluation rows missing:"; cat "$RES/missing_rows.txt"; }
[ ${#EVR[@]} -gt 0 ] || fail "no checkpoint family to evaluate"
EV="python scripts/40_eval_transfer.py --n 2000 --fast 1 --fast_check 10"
step eval $EV --rung "$R" --out "$RES/eval/rung$R" --sets InfographicVQA DocVQA "${EVR[@]}" || fail "main evaluation"
if [ -n "$TRANSFER_SETS" ] && [ ${#TRR[@]} -gt 0 ]; then
    # shellcheck disable=SC2086
    step transfer $EV --rung "$R" --out "$RES/transfer/rung$R" --sets $TRANSFER_SETS "${TRR[@]}" || ts "transfer failed (main results unaffected)"
fi
r3_unchanged || ts "!!!!! WARNING: run 3's files changed during the run (they are read-only inputs) !!!!!"
step summary python scripts/96_refiner4_summary.py --root "$RES" --rung "$R" --run2 outputs/results/refiner_run2
step figure python scripts/97_refiner4_figures.py --root "$RES" --rung "$R" --out "$RES/refiner4_curves_rung$R.png"
ts "REFINER4 DONE"
