#!/usr/bin/env bash
# Local watcher (rule 8: results off-pod): every 5 min copy the hybrid pilot's results, logs and
# final checkpoints from the pod into outputs/. Exits after the pipeline has ended (three final
# pulls inside the pod's 420 s stop grace) or when the pod is unreachable 5 times in a row.
#   bash scripts/pull_pilot_results.sh "ssh -i ~/.ssh/runpod_ed25519 -p 22109 root@194.68.245.150"
set -u
SSH="$1 -o ConnectTimeout=20"
OUT="$(cd "$(dirname "$0")/.." && pwd)/outputs"
pull() {
    $SSH 'cd /workspace && tar czf - --ignore-failed-read --exclude="merger_step*" results/latency results/latency_v2 results/smoke_armA/preds_hyb*.jsonl results/smoke_armA/summary_hyb*.txt ckpt_hybrid logs_hybrid logs_smoke hybrid_pipeline.log 2>/dev/null' \
        | tar xzf - -C "$OUT" 2>/dev/null
    [ -s "$OUT/hybrid_pipeline.log" ]
}
fails=0
while true; do
    if pull; then fails=0; else fails=$((fails + 1)); fi
    if grep -q "pipeline exit code" "$OUT/hybrid_pipeline.log" 2>/dev/null; then
        sleep 200; pull; sleep 150; pull
        echo "pipeline ended:"; tail -4 "$OUT/hybrid_pipeline.log"; exit 0
    fi
    if [ "$fails" -ge 5 ]; then echo "pod unreachable 5 times; last log:"; tail -4 "$OUT/hybrid_pipeline.log"; exit 1; fi
    sleep 300
done
