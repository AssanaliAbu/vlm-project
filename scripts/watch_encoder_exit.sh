#!/usr/bin/env bash
# Local watcher for the encoder-exit run: copies /workspace/results_ee to outputs/results/encoder_exit
# every INTERVAL s (checkpoints included; *.pt is git-ignored); ends after the copy that contains
# "ENCEXIT DONE".
#   nohup bash scripts/watch_encoder_exit.sh HOST PORT > LOG 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-60}; MAX_FAIL=${MAX_FAIL:-15}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@$HOST"
R=outputs/results/encoder_exit; mkdir -p "$R"
fail=0
while true; do
    if timeout 600 $SSH "cd /workspace/results_ee && tar czf - ." | tar xzf - -C "$R"; then
        fail=0; echo "[$(date -u +%T)] copied"
    else
        fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"
    fi
    if grep -q "ENCEXIT DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "encoder exit done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
