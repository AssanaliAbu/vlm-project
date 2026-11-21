#!/usr/bin/env bash
# Paper P10 phase 1 "think longer or look closer" (rule + implementation entries in notes/decisions.md, 2026-11-18).
# One pipeline per pod, TAG = a (timing pod: RTX PRO 4500 Blackwell Server Edition; fit, gates, timing, features) or b (thinking
# rows only). Resume-safe: re-run with the same command after a container restart or a stop; finished jobs are skipped.
#   setup -> selftest (hard gates; stop if they fail) -> [a: smoke] -> WAIT for $RES/GO_$TAG (written after the cost projection is
#   committed; sourced; sets JOBS="job job ...") -> jobs in order -> PAPERP10 DONE
# Jobs: fit | gatefit | timing | feat | think:SET:ROW[,ROW...]   (SET = InfographicVQA | DocVQA | ChartQA)
# THINKING MODE is ON only for the thinking rows the P10 rule names (t280 / t560 / t1120 / t1120pool6 / zt_p1120 / ctl_*).
# Exit trap: stop the pod STOP_GRACE s after success, FAIL_GRACE s after a failure, unless $RES/NOSTOP_$TAG appears.
# Safety stop SAFETY s after the (re)start, whatever happens.
#   GIT_COMMIT=<hash> TAG=a nohup bash scripts/run_paper_p10.sh > /workspace/results_p10/logs_a/pipeline.log 2>&1 < /dev/null &
set -uo pipefail
: "${GIT_COMMIT:?}"; : "${TAG:?}"
export HF_HOME=/root/local/hf_cache PYTHONUNBUFFERED=1 GIT_COMMIT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RES=${RES:-/workspace/results_p10}; L=$RES/logs_$TAG; mkdir -p "$RES" "$L" /root/local/hf_cache /workspace/p10_images
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
podenv() { eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"; }
stop_pod() {
    code=$?
    if [ "$code" -ne 0 ]; then grace=${FAIL_GRACE:-900}; else grace=${STOP_GRACE:-300}; fi
    ts "paper-p10 pipeline ($TAG) exit code $code; stopping pod in ${grace}s unless $RES/NOSTOP_$TAG appears"
    for _ in $(seq 1 $(( grace / 15 ))); do [ -f "$RES/NOSTOP_$TAG" ] && { ts "NOSTOP found: not stopping"; return; }; sleep 15; done
    podenv; ts "runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
}
if [ "${NO_STOP:-0}" != "1" ]; then trap stop_pod EXIT; fi
SAFETY=${SAFETY:-46800}          # 13 h at $0.72/hr = $9.4 per pod (two pods: about the $19 stop-and-report limit, 2026-11-20 amendment)
( podenv; sleep "$SAFETY"; echo "[$(date -u +%FT%TZ)] SAFETY STOP" >> "$L/safety.log"; runpodctl stop pod "$RUNPOD_POD_ID" ) > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TH=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
if [ -z "$TH" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    TH=$(awk -v q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" 'BEGIN { if (q > 0) print int(q / p) }')
fi
TH=${TH:-$(nproc)}; [ "$TH" -ge 1 ] 2>/dev/null || TH=$(nproc)
export OMP_NUM_THREADS=$TH
ts "code at $(pwd), commit $GIT_COMMIT, tag $TAG; CPU threads $TH (nproc $(nproc)); results $RES; safety stop in ${SAFETY}s"
ts "THINKING MODE ON only for the P10 thinking rows (t280 / t560 / t1120 / t1120pool6 / zt_p1120 / ctl_rep / ctl_rand); all other rows non-thinking"
fail() { ts "FAILED: $1"; ts "PAPERP10 DONE"; exit 2; }
step() { local name=$1; shift; ts "start $name"; "$@" >> "$L/$name.log" 2>&1; local rc=$?; ts "$name exit code $rc"; return $rc; }

# ---- setup (idempotent; the container disk is lost on a stop, /workspace is kept)
[ -f /root/local/venv/bin/activate ] || python3 -m venv --system-site-packages /root/local/venv
source /root/local/venv/bin/activate
pip install -q transformers==5.15.0 datasets==5.2.0 accelerate pillow safetensors numpy > "$L/pip.log" 2>&1 || fail "pip"
python -c "import torch, torchvision, transformers, datasets; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))" | tee -a "$L/env.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> "$L/env.log"
free -g >> "$L/env.log"; nproc >> "$L/env.log"
sha256sum "$(python -c 'import transformers.models.gemma4.modeling_gemma4 as m; print(m.__file__)')" >> "$L/env.log"
step model_dl hf download google/gemma-4-E4B-it || fail "model download"
P="python scripts/84_paper_p10.py --threads $TH --out $RES --tag $TAG --cache-dir /workspace/p10_images --refiner-ckpt /workspace/ckpt/conv_0_final.pt"   # the F19 .pt is copied there (not in git)

if ! grep -q "SELFTEST PASSED" "$L/selftest.log" 2>/dev/null; then
    step selftest $P --mode selftest || fail "selftest gates (see $L/selftest.log)"
fi
if [ "$TAG" = "a" ] && ! grep -q "^DONE" "$L/smoke.log" 2>/dev/null; then
    step smoke $P --mode smoke --n 64 || fail "smoke (see $L/smoke.log)"
fi
ts "SELFTEST/SMOKE PASSED"
ts "waiting for $RES/GO_$TAG"
for _ in $(seq 1 $(( ${GO_WAIT:-7200} / 15 ))); do [ -f "$RES/GO_$TAG" ] && break; sleep 15; done
[ -f "$RES/GO_$TAG" ] || fail "no GO within ${GO_WAIT:-7200}s"
JOBS=""; BS=64; BS1120=32; NFIT=3000            # GO may set NFIT=2000 (the amendment's first cost cut)
source "$RES/GO_$TAG"
ts "GO: JOBS='$JOBS' BS=$BS BS1120=$BS1120 NFIT=$NFIT"
for job in $JOBS; do
    name=$(echo "$job" | tr ':,' '__')
    if grep -q "^DONE" "$L/$name.log" 2>/dev/null; then ts "skip $name (done)"; continue; fi
    case "$job" in
        fit) step "$name" $P --mode fit --n-fit "${NFIT:-3000}" --bs-1120 "$BS1120" || fail "$job" ;;
        gatefit) step "$name" python scripts/86_paper_p10_gates.py --dir "$RES" || fail "$job" ;;
        timing) step "$name" $P --mode timing --gate-dir "$RES/gate" || fail "$job" ;;
        feat) step "$name" $P --mode feat || fail "$job" ;;
        think:*) IFS=: read -r _ S R <<< "$job"
                 # shellcheck disable=SC2046
                 step "$name" $P --mode think --set "$S" --rows $(echo "$R" | tr ',' ' ') --bs "$BS" --bs-1120 "$BS1120" || fail "$job" ;;
        *) fail "unknown job $job" ;;
    esac
done
ts "PAPERP10 DONE"
