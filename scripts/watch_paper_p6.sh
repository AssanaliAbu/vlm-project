#!/usr/bin/env bash
# Local watcher for the paper P6 run: copies /workspace/results_p6 to outputs/results/paper_p6_test every INTERVAL s
# (GO excluded), reports whether the pipeline process is alive (a container restart kills it: then relaunch with the
# same command, it resumes); ends after the copy whose logs/pipeline.log contains "PAPERP6 DONE".
#   nohup bash scripts/watch_paper_p6.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p6_test; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p6 && tar czf - --exclude=./GO ." | tar xzf - -C "$R"; then
        alive=$(timeout 60 $SSH "pgrep -f run_paper_p6.sh > /dev/null && echo alive || echo DEAD" 2>/dev/null)
        fail=0; echo "[$(date -u +%T)] copied; pipeline $alive"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PAPERP6 DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "paper p6 done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
