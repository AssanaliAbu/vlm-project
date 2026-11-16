#!/usr/bin/env bash
# Local watcher for refiner run 2: every INTERVAL seconds copy the pod's results and checkpoints
# into the repository (results are committed later; *.pt is git-ignored). Tolerates SSH failures;
# ends after the pod has been unreachable for MAX_FAIL consecutive tries (pod stopped) or when the
# pipeline log says PIPELINE DONE (one last copy first).
#   nohup bash scripts/watch_run2.sh HOST PORT > /tmp/watch_run2.log 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes root@$HOST"
R=outputs/results/refiner_run2; K=outputs/ckpt_refiner2; mkdir -p "$R" "$K"
fail=0
while true; do
    ok=1
    timeout 900 $SSH "cd /workspace/results_run2 && tar czf - ." | tar xzf - -C "$R" || ok=0
    timeout 900 $SSH "cd /workspace/ckpt_refiner2 2>/dev/null && tar czf - --exclude='*_last.pt' ." | tar xzf - -C "$K" || ok=0
    if [ $ok = 1 ]; then fail=0; echo "[$(date -u +%T)] copied"; else fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"; fi
    if grep -q "PIPELINE DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "pipeline done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
