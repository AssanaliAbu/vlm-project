#!/usr/bin/env bash
# Local watcher for the two-scale control (same as scripts/watch_fovea.sh, ends on TWOSCALE DONE).
#   nohup bash scripts/watch_unpool.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes root@$HOST"
R=outputs/results/fovea_gates; mkdir -p "$R"
fail=0
while true; do
    if timeout 900 $SSH "cd /workspace/results_fovea && tar czf - ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "TWOSCALE DONE" "$R/logs/twoscale_pipeline.log" 2>/dev/null; then echo "twoscale done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
