#!/usr/bin/env bash
# Laptop-side off-pod copy for a refiner-4 pipeline, used instead of watch_refiner4.sh when its compressed tar stream is too
# slow for the host (2026-11-24, rung 280 on a Community RTX 5090: the gzip stream ran at about 0.4 MB/s while plain scp ran
# above 4 MB/s, so watch_refiner4.sh's 1,800 s checkpoint copy would never complete). Plain rsync (no compression), every
# INTERVAL seconds:
#   /workspace/results_r4_rung<R>/            -> outputs/results/refiner_run4/rung<R>/       (everything except *.tmp)
#   /workspace/ckpt_r4_rung<R>/28k/ and 4k*/  -> outputs/ckpt_refiner4/rung<R>/...            (everything: resume.pt, logs, step and best checkpoints)
#   /workspace/ckpt_r4_rung<R>/{selftest,dry} -> the same layout, without *.pt (logs and summaries only)
# rsync writes each file under a temporary name and renames it, so a local file is always a complete copy of some version.
# Ends when the pipeline log (copied) shows a successful REFINER4 DONE after its last LAUNCH line (watch_refiner4.sh's rule).
#   nohup bash scripts/sync_refiner4.sh HOST PORT RUNG > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; RUNG=$3; INTERVAL=${INTERVAL:-300}
cd "$(dirname "$0")/.."
E="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes"
PRES=/workspace/results_r4_rung$RUNG; PCK=/workspace/ckpt_r4_rung$RUNG
R=outputs/results/refiner_run4/rung$RUNG; K=outputs/ckpt_refiner4/rung$RUNG; mkdir -p "$R" "$K"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
RS="rsync -a --exclude=*.tmp --timeout=600"
while true; do
    ok=1
    timeout 1800 $RS -e "$E" "root@$HOST:$PRES/" "$R/" || ok=0
    timeout 3600 $RS -e "$E" --include='28k/***' --include='4k*/***' --exclude='*' "root@$HOST:$PCK/" "$K/" || ok=0
    timeout 900 $RS -e "$E" --exclude='*.pt' --include='selftest/***' --include='dry/***' --exclude='*' --prune-empty-dirs "root@$HOST:$PCK/" "$K/" || ok=0
    if [ $ok = 1 ]; then
        newest=$(TZ=UTC find "$K" -name resume.pt -path '*/28k/*' -printf '%TY-%Tm-%TdT%TH:%TM:%TSZ\n' 2>/dev/null | head -1)
        ts "synced (28k resume.pt local mtime ${newest:-none})"
    else ts "sync round had an error (files already copied stay; retrying next round)"; fi
    read -r lid lst <<< "$(bash scripts/watch_refiner4.sh --launch-state "$R/logs/pipeline.log")"
    if [ "$lst" = ok ]; then ts "pipeline done (launch $lid)"; exit 0; fi
    [ "$lst" = failed ] && ts "!!!!! PIPELINE FAILED (launch $lid): see $R/logs/pipeline.log; still syncing !!!!!"
    sleep "$INTERVAL"
done
