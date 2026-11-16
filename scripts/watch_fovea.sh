#!/usr/bin/env bash
# Local watcher for the fovea gates: every INTERVAL seconds copy /workspace/results_fovea from the
# pod into outputs/results/fovea_gates/. Tolerates SSH failures; ends after MAX_FAIL consecutive
# failures (pod stopped) or once the pipeline log says PIPELINE DONE (after one last copy).
#   nohup bash scripts/watch_fovea.sh HOST PORT > /tmp/watch_fovea.log 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/fovea_gates; mkdir -p "$R"
fail=0
while true; do
    if timeout 900 $SSH "cd /workspace/results_fovea && tar czf - ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "PIPELINE DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "pipeline done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
