#!/usr/bin/env bash
# Local watcher for the paper P1 + P2 run on one device: copies /workspace/results_p1 to
# outputs/results/paper_p1 every INTERVAL s; ends after the copy whose logs_<DEV>/pipeline.log contains
# "PAPERP1 DONE". thresholds.json / GO / timing_sample.json are never overwritten locally once present.
#   nohup bash scripts/watch_paper_p1.sh HOST PORT DEV > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; DEV=$3; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/paper_p1; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_p1 && tar czf - --exclude=./GO --exclude=./thresholds.json ." | tar xzf - -C "$R"; then
        [ -f "$R/thresholds.json" ] || timeout 120 $SSH "cat /workspace/results_p1/thresholds.json" > "$R/thresholds.json.pod_$DEV" 2>/dev/null
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PAPERP1 DONE" "$R/logs_$DEV/pipeline.log" 2>/dev/null; then echo "paper p1 $DEV done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
