#!/usr/bin/env bash
# Local watcher for the prefill-zoom v2 run on one device: copies /workspace/results_pz2 to
# outputs/results/prefill_zoom_v2 every INTERVAL s; ends after the copy whose logs_<DEV>/pipeline.log
# contains "PREFILLZOOM2 DONE".
#   nohup bash scripts/watch_prefill_zoom.sh HOST PORT DEV > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; DEV=$3; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/prefill_zoom_v2; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_pz2 && tar czf - ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PREFILLZOOM2 DONE" "$R/logs_$DEV/pipeline.log" 2>/dev/null; then echo "prefill zoom $DEV done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
