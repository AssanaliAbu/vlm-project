#!/usr/bin/env bash
# Local watcher for refiner run 3: every INTERVAL seconds copy the pod's results (small, full copy) and the NEW or
# CHANGED checkpoint files (incremental: files modified since the previous successful copy, by the pod's clock) into
# the repository. Results are committed later; *.pt is git-ignored (outputs/**/*.pt). resume.pt (about 100 MB per
# rung, all arms' weights + optimiser states) is copied too, so a run can be continued on another pod.
# Tolerates SSH failures; ends after MAX_FAIL consecutive failures (pod stopped) or when the pipeline log says
# REFINER3 DONE (one last copy first).
#   nohup bash scripts/watch_refiner3.sh HOST PORT > /tmp/watch_refiner3.log 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes root@$HOST"
R=outputs/results/refiner_run3; K=outputs/ckpt_refiner3; mkdir -p "$R" "$K"
STAMP=$K/.last_copy_epoch; [ -s "$STAMP" ] || echo 0 > "$STAMP"
fail=0
while true; do
    ok=1; since=$(cat "$STAMP")
    now=$(timeout 60 $SSH "date +%s") || ok=0
    if [ $ok = 1 ]; then
        timeout 900 $SSH "cd /workspace/results_r3 && tar czf - ." | tar xzf - -C "$R" || ok=0
        since=$(( $(cat "$STAMP") - 120 ))
        timeout 1800 $SSH "cd /workspace/ckpt_r3 2>/dev/null && find . -type f ! -name '*.tmp' -newermt @$since -print0 | tar czf - --null -T -" \
            | tar xzf - -C "$K" || ok=0
        [ $ok = 1 ] && echo "$now" > "$STAMP"
    fi
    if [ $ok = 1 ]; then fail=0; echo "[$(date -u +%T)] copied (pod files newer than $(date -u -d @"$since" +%T))"; else fail=$((fail + 1)); echo "[$(date -u +%T)] copy failed ($fail)"; fi
    if grep -q "REFINER3 DONE" "$R/logs/pipeline.log" 2>/dev/null; then echo "pipeline done"; exit 0; fi
    [ $fail -ge "$MAX_FAIL" ] && { echo "pod unreachable, stopping watcher"; exit 0; }
    sleep "$INTERVAL"
done
