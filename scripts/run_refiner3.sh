#!/usr/bin/env bash
# Refiner run 3 (rule: notes/decisions.md, "2026-11-21 ... Refiner run 3 rule (coordinator)"). ONE pipeline on one pod,
# resume-safe (re-run the same command after a container restart; finished stages are skipped, training resumes from
# resume.pt):
#   setup -> data (06 base mix + 43 28k mix, both sha-checked; 88 split) -> selftest (scripts/89 step-0 / frozen / suffix
#   checks at both rungs, resume test with scripts/90, a 3-question scripts/40 smoke) -> dry run (1,000 training rows per
#   rung, six arms, validation pass of 250 held-out rows uncached + cached; scripts/90 projection)
#   -> [MODE=full only] WAIT for $RES/GO (written by the operator after the user's yes; sourced, may set TRANSFER_SETS,
#      REEVAL_4K_CONV=1, CHUNK140, CHUNK280) -> training rung 140, rung 280 -> best-val selection -> main evaluation
#      (InfographicVQA / DocVQA, best-val 28k rows + 4k references) -> transfer evaluation (never-trained-on sets)
#   -> summary (scripts/91) + figure (scripts/92) -> REFINER3 DONE.
# MODE=selftest or MODE=dry end after that stage (the pod then stops: container disk, model and mix are lost).
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP exists (or NO_STOP=1).
# Hard stop: the pod is stopped at an ABSOLUTE deadline written on the first start ($RES/deadline_epoch), default
# CAP_USD / PRICE hours minus 30 min ($13 / $0.72 -> 17.55 h), whatever happens and across restarts.
# Needs: the 4k reference checkpoints under $REF4K with repo-relative paths (verified against
# outputs/results/refiner_run3/ref4k_sha256.txt); container disk >= 50 GB (model ~16 GB, mixes ~10 GB, checkpoints ~2 GB).
#   GIT_COMMIT=<hash> MODE=full nohup bash scripts/run_refiner3.sh > /workspace/results_r3/logs/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"
MODE=${MODE:-full}
case "$MODE" in selftest|dry|full) ;; *) echo "MODE must be selftest, dry or full"; exit 2;; esac
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_r3}; CK=${CK:-/workspace/ckpt_r3}; REF4K=${REF4K:-/workspace/ckpt_4k}; D=${DATA:-/root/local/data}
L=$RES/logs; mkdir -p "$RES" "$L" "$CK" "$D" /root/local/hf_cache
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-900}; else grace=${STOP_GRACE:-300}; fi
    ts "refiner-3 pipeline (MODE=$MODE) exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
CAP_USD=${CAP_USD:-13}; PRICE=${PRICE:-0.72}
[ -s "$RES/deadline_epoch" ] || echo $(( $(date +%s) + $(python3 -c "print(int($CAP_USD / $PRICE * 3600) - 1800)") )) > "$RES/deadline_epoch"
LEFT=$(( $(cat "$RES/deadline_epoch") - $(date +%s) ))
[ "$LEFT" -gt 60 ] || { ts "hard-stop deadline already passed"; exit 2; }
( podenv; sleep "$LEFT"; echo "[$(date -u +%FT%TZ)] HARD STOP (\$$CAP_USD deadline)" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT, MODE $MODE; CPU threads $TH (nproc $(nproc)); results $RES; hard stop in ${LEFT}s ($(date -u -d @"$(cat "$RES/deadline_epoch")" +%FT%TZ))"
fail() { ts "FAILED: $1"; ts "REFINER3 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" >> "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }
ARMS="conv:0 conv:1 conv:2 attn:0 attn:1 attn:2"
RUNGS="140:560 280:1120"
CHUNK140=${CHUNK140:-6}; CHUNK280=${CHUNK280:-3}
chunk() { [ "$1" = 140 ] && echo "$CHUNK140" || echo "$CHUNK280"; }

# ---- setup (idempotent)
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 accelerate datasets==5.2.0 pillow safetensors numpy matplotlib > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee -a "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; df -h /root /workspace >> "$L/env.log"
( cd "$REF4K" && sha256sum -c "$OLDPWD/outputs/results/refiner_run3/ref4k_sha256.txt" ) >> "$L/env.log" 2>&1 || fail "4k reference checkpoints missing or changed under $REF4K"
( hf download google/gemma-4-E4B-it > "$L/model_dl.log" 2>&1; echo "model download exit $?" >> "$L/model_dl.log" ) &
DL=$!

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
if [ ! -s "$D/r3_split/split_report.json" ]; then
    step split python scripts/88_refiner3_split.py --mix "$D/mix_32k" --out "$D/r3_split" --n_val 1000 --seed 0 || fail "88"
fi
cp "$D/r3_split/split_report.json" "$RES/split/"
wait "$DL"; grep -q "model download exit 0" "$L/model_dl.log" || fail "model download"
T89="python scripts/89_train_refiners3.py --mix $D/mix_32k --split $D/r3_split --threads $TH"

# ---- selftest
if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    rm -rf "$CK/selftest_a" "$CK/selftest_b" "$CK/selftest_c" "$RES/selftest"
    ST="--rung 140 --arms $ARMS --chunk $CHUNK140 --max_train 40 --val_n 8 --val_every 2"
    # shellcheck disable=SC2086
    step selftest_a1 $T89 $ST --out "$CK/selftest_a" --stop_after_steps 3; rc=$?
    [ $rc = 3 ] || fail "selftest a1: expected exit code 3 (stop after step 3), got $rc"
    # shellcheck disable=SC2086
    step selftest_a2 $T89 $ST --out "$CK/selftest_a" || fail "selftest a2 (resume)"
    # shellcheck disable=SC2086
    step selftest_b $T89 $ST --out "$CK/selftest_b" || fail "selftest b (reference)"
    step selftest_resume python scripts/90_refiner3_tools.py resume_check --a "$CK/selftest_a/rung140_t560" --b "$CK/selftest_b/rung140_t560" || fail "resume check"
    # shellcheck disable=SC2086
    step selftest_c $T89 --rung 280 --arms $ARMS --chunk $CHUNK280 --max_train 16 --val_n 4 --val_every 1 --out "$CK/selftest_c" || fail "selftest c (rung 280)"
    step selftest_select python scripts/90_refiner3_tools.py select --dir "$CK/selftest_b/rung140_t560" || fail "select"
    step selftest_eval python scripts/40_eval_transfer.py --rung 140 --out "$RES/selftest/eval140" --n 3 --fast 1 --fast_check 3 \
        --sets InfographicVQA DocVQA OCRBench --ckpt "28k=$CK/selftest_b/rung140_t560/best/*_best.pt" \
        --ckpt "4k=$REF4K/outputs/ckpt_refiner/rung140/attn_[012]_final.pt" \
        --ckpt "4kc=$REF4K/outputs/ckpt_refiner2/runA/rung140_t560/conv_[012]_final.pt" || fail "eval smoke"
    for f in selftest_a1 selftest_a2 selftest_b selftest_c; do
        grep -h "\[rule 1\]\|\[rule 2\]\|\[suffix check\]\|\[resume\]" "$L/$f.log" | sed "s/^/$f: /" >> "$L/selftest.log"
    done
    mkdir -p "$RES/selftest"; cp "$CK/selftest_b/rung140_t560/summary.json" "$RES/selftest/summary_b140.json"
    cp "$CK/selftest_c/rung280_t1120/summary.json" "$RES/selftest/summary_c280.json"
    echo "SELFTEST PASSED" >> "$L/selftest.log"; ts "SELFTEST PASSED"
fi
[ "$MODE" = selftest ] && { ts "REFINER3 DONE"; exit 0; }

# ---- dry run: 1,000 training rows per rung, validation on 250 held-out rows at step 0 (uncached) and at the end (cached)
if ! grep -q "^total" "$RES/dry/projection.txt" 2>/dev/null; then
    for RT in $RUNGS; do
        R=${RT%:*}
        # shellcheck disable=SC2086
        [ -s "$CK/dry/rung${RT/:/_t}/summary.json" ] || step dry_$R $T89 --rung "$R" --arms $ARMS --chunk "$(chunk "$R")" \
            --max_train 1000 --val_n 250 --val_every 100000 --resume 0 --out "$CK/dry" || fail "dry run rung $R"
    done
    mkdir -p "$RES/dry"
    for RT in $RUNGS; do cp "$CK/dry/rung${RT/:/_t}/summary.json" "$RES/dry/summary_rung${RT%:*}.json"; done
    SPENT=$(python3 -c "import time; print(round(($(date +%s) - $(cat "$RES/deadline_epoch") + int($CAP_USD / $PRICE * 3600) - 1800) / 3600, 2))")
    python scripts/90_refiner3_tools.py project --dry "$CK/dry" --split "$D/r3_split" --spent_h "$SPENT" --price "$PRICE" --cap "$CAP_USD" \
        --out "$RES/dry/projection.json" > "$RES/dry/projection.txt" 2>&1 || fail "projection"
fi
cat "$RES/dry/projection.txt"
[ "$MODE" = dry ] && { ts "REFINER3 DONE"; exit 0; }

# ---- GO (the user's yes, relayed by the operator; the file is sourced)
ts "waiting for $RES/GO"
for _ in $(seq 1 $(( ${GO_WAIT:-7200} / 15 ))); do [ -f "$RES/GO" ] && break; sleep 15; done
[ -f "$RES/GO" ] || fail "no GO within ${GO_WAIT:-7200}s"
# shellcheck disable=SC1091
source "$RES/GO"
TRANSFER_SETS=${TRANSFER_SETS-"OCRBench AI2D MMStar POPE"}; REEVAL_4K_CONV=${REEVAL_4K_CONV:-0}
ts "GO: transfer sets '$TRANSFER_SETS', re-evaluate 4k conv $REEVAL_4K_CONV, chunks $CHUNK140 / $CHUNK280"

# ---- training (resumes from resume.pt), then best-val selection
for RT in $RUNGS; do
    R=${RT%:*}; OD="$CK/full/rung${RT/:/_t}"
    if [ ! -s "$OD/summary.json" ]; then
        # shellcheck disable=SC2086
        step train_$R $T89 --rung "$R" --arms $ARMS --chunk "$(chunk "$R")" --val_every 200 --out "$CK/full" || fail "training rung $R"
    fi
    step select_$R python scripts/90_refiner3_tools.py select --dir "$OD" || fail "select rung $R"
    mkdir -p "$RES/train/rung${RT/:/_t}/best"
    cp "$OD"/summary.json "$OD"/train_log.jsonl "$OD"/val_log.jsonl "$RES/train/rung${RT/:/_t}/"; cp "$OD/best/best.json" "$RES/train/rung${RT/:/_t}/best/"
done

# ---- main evaluation (resumes from its prediction files), then transfer evaluation
EV="python scripts/40_eval_transfer.py --n 2000 --fast 1 --fast_check 10"
for RT in $RUNGS; do
    R=${RT%:*}; OD="$CK/full/rung${RT/:/_t}"
    X=(); [ "$REEVAL_4K_CONV" = 1 ] && X=(--ckpt "4k=$REF4K/outputs/ckpt_refiner2/runA/rung${RT/:/_t}/conv_[012]_final.pt")
    step eval_$R $EV --rung "$R" --out "$RES/eval/rung$R" --sets InfographicVQA DocVQA --ckpt "28k=$OD/best/*_best.pt" \
        --ckpt "4k=$REF4K/outputs/ckpt_refiner/rung$R/attn_[012]_final.pt" "${X[@]}" || fail "main evaluation rung $R"
done
if [ -n "$TRANSFER_SETS" ]; then
    for RT in $RUNGS; do
        R=${RT%:*}; OD="$CK/full/rung${RT/:/_t}"
        # shellcheck disable=SC2086
        step transfer_$R $EV --rung "$R" --out "$RES/transfer/rung$R" --sets $TRANSFER_SETS --ckpt "28k=$OD/best/*_best.pt" || ts "transfer rung $R failed (main results unaffected)"
    done
fi
step summary python scripts/91_refiner3_summary.py --root "$RES" --run2 outputs/results/refiner_run2
step figure python scripts/92_refiner3_figures.py --root "$RES" --out "$RES/refiner3_curves.png"
ts "REFINER3 DONE"
