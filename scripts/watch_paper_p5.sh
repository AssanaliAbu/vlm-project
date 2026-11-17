#!/usr/bin/env bash
# Local watcher for the paper P5 run: copies /workspace/results_p5 to outputs/results/paper_p5 every INTERVAL s
# (GO excluded); ends after the copy whose logs/pipeline.log contains "PAPERP5 DONE".
#   nohup bash scripts/watch_paper_p5.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p5; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p5 && tar czf - --exclude=./GO ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PAPERP5 DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "paper p5 done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
