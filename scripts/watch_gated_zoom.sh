#!/usr/bin/env bash
# Local watcher for the gated-zoom run: copies /workspace/results_gz to outputs/results/gated_zoom
# every INTERVAL s; ends after the copy that contains "GATEDZOOM DONE".
#   nohup bash scripts/watch_gated_zoom.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/gated_zoom; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_gz && tar czf - ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "GATEDZOOM DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "gated zoom done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
