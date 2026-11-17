#!/usr/bin/env bash
# Local watcher for the paper P3 run on one device: copies /workspace/results_p3 to outputs/results/paper_p3 every
# INTERVAL s (GO, POPE_CUT, NOSTOP and the copied inputs are not copied back); ends after the copy whose
# logs_<DEV>/pipeline.log contains "PAPERP3 DONE".
#   nohup bash scripts/watch_paper_p3.sh HOST PORT DEV > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; DEV=$3; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p3; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p3 && tar czf - --exclude=./GO --exclude=./POPE_CUT --exclude=./NOSTOP --exclude=./thresholds_p1.json --exclude=./timing_sample.json ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PAPERP3 DONE" "$R/logs_$DEV/pipeline.log" 2>/dev/null; then echo "paper p3 $DEV done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
