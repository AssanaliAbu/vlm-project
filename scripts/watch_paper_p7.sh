#!/usr/bin/env bash
# Local watcher for the paper P7 run: copies /workspace/results_p7 to outputs/results/paper_p7_lookthink every INTERVAL s
# (GO excluded); reports whether the pipeline process is alive and whether the GPU is busy, and prints "IDLE ALERT" when
# the pipeline is dead or the GPU has been idle for IDLE_N consecutive polls while not waiting for GO (a container restart
# kills the pipeline: relaunch with the same command, it resumes); ends after the copy whose logs/pipeline.log contains
# "PAPERP7 DONE".
#   nohup bash scripts/watch_paper_p7.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}; IDLE_N=${IDLE_N:-3}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p7_lookthink; mkdir -p "$R"
fail=0; idle=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p7 && tar czf - --exclude=./GO ." | tar xzf - -C "$R"; then
        st=$(timeout 60 $SSH "pgrep -f run_paper_p7.sh > /dev/null && echo alive || echo DEAD; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" 2>/dev/null | tr '\n' ' ')
        fail=0
        waiting=0; tail -n 1 "$R/logs/pipeline.log" 2>/dev/null | grep -q "waiting for" && waiting=1
        util=$(echo "$st" | awk '{print $2}' | tr -d '%,')
        if echo "$st" | grep -q DEAD || { [ "$waiting" = 0 ] && [ "${util:-0}" -lt 5 ] 2>/dev/null; }; then idle=$((idle + 1)); else idle=0; fi
        echo "[$(date -u +%T)] copied; $st; idle polls $idle"
        [ $idle -ge "$IDLE_N" ] && echo "[$(date -u +%T)] IDLE ALERT"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if tail -n 4 "$R/logs/pipeline.log" 2>/dev/null | grep -q "PAPERP7 DONE"; then echo "paper p7 done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
