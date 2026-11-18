#!/usr/bin/env bash
# Local watcher for one P10 pod: copies /workspace/results_p10 to outputs/results/paper_p10 every INTERVAL s (GO / NOSTOP files
# excluded; per-pod file names, so the two pods' copies do not collide); reports whether the pipeline process is alive and the GPU
# busy, and prints "IDLE ALERT" when the pipeline is dead or the GPU has been idle for IDLE_N polls while not waiting for GO.
# Ends after the copy whose logs_TAG/pipeline.log contains "PAPERP10 DONE", or when the pod is unreachable MAX_FAIL times.
#   nohup bash scripts/watch_paper_p10.sh TAG HOST PORT > outputs/results/paper_p10/watch_TAG.log 2>&1 &
set -u
TAG=$1; HOST=$2; PORT=$3; INTERVAL=${INTERVAL:-180}; MAX_FAIL=${MAX_FAIL:-10}; IDLE_N=${IDLE_N:-3}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p10; mkdir -p "$R"
fail=0; idle=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p10 && tar czf - --exclude='./GO_*' --exclude='./NOSTOP_*' ." | tar xzf - -C "$R"; then
        st=$(timeout 60 $SSH "pgrep -f run_paper_p10.sh > /dev/null && echo alive || echo DEAD; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" 2>/dev/null | tr '\n' ' ')
        fail=0
        waiting=0; tail -n 1 "$R/logs_$TAG/pipeline.log" 2>/dev/null | grep -q "waiting for" && waiting=1
        util=$(echo "$st" | awk '{print $2}' | tr -d '%,')
        if echo "$st" | grep -q DEAD || { [ "$waiting" = 0 ] && [ "${util:-0}" -lt 5 ] 2>/dev/null; }; then idle=$((idle + 1)); else idle=0; fi
        echo "[$(date -u +%T)] copied; $st; idle polls $idle; $(tail -n 1 "$R/logs_$TAG/pipeline.log" 2>/dev/null | cut -c1-160)"
        [ $idle -ge "$IDLE_N" ] && echo "[$(date -u +%T)] IDLE ALERT"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if tail -n 4 "$R/logs_$TAG/pipeline.log" 2>/dev/null | grep -q "PAPERP10 DONE"; then echo "paper p10 ($TAG) done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
