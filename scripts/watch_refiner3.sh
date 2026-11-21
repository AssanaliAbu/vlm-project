#!/usr/bin/env bash
# Local watcher for refiner run 3. Every INTERVAL seconds:
#   * results (small): the pod's /workspace/results_r3 as one tar into a STAGING folder; moved into
#     outputs/results/refiner_run3 file by file (rename) only if ssh and tar both succeeded;
#   * checkpoints: files under /workspace/ckpt_r3 modified since the previous successful round (pod clock), into a
#     staging folder, then renamed into outputs/ckpt_refiner3. resume.pt (~100 MB per rung) is included; the local
#     previous copy is replaced only by a completely received new one. *.tmp files are never copied;
#   * health: whether run_refiner3.sh is still running on the pod (loud "PIPELINE NOT RUNNING" line if not, before DONE),
#     and a loud "STALL" line if neither the pipeline log nor any training / evaluation log advanced for STALL_MIN (20)
#     minutes (not while the pipeline waits for GO).
# If the remote tar reports a file changed while being read (exit 1), only *.jsonl / *.log of that round are installed (an
# append-only log copied mid-append is a valid prefix); files rewritten in place (summary.json, best.json, *_best.pt, ...) and
# all checkpoints wait for the next clean round (the incremental stamp is not advanced).
# "REFINER3 DONE" is tested only after a successful round. SSH failures never end the watcher: it keeps retrying and
# prints a loud line from MAX_FAIL consecutive failures on (the pod may be stopped; stop the watcher by hand).
#   nohup bash scripts/watch_refiner3.sh HOST PORT > /tmp/watch_refiner3.log 2>&1 &
set -u
HOST=$1; PORT=$2; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}; STALL_MIN=${STALL_MIN:-20}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes root@$HOST"
R=outputs/results/refiner_run3; K=outputs/ckpt_refiner3; mkdir -p "$R" "$K"
STAMP=$K/.last_copy_epoch; [ -s "$STAMP" ] || echo 0 > "$STAMP"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
install_from() {   # staging dir -> target dir, file by file (rename on the same filesystem); $3 = logs: only *.jsonl / *.log
    local st=$1 tgt=$2 only=${3:-all}
    (cd "$st" && if [ "$only" = logs ]; then find . -type f \( -name '*.jsonl' -o -name '*.log' \) -print0; else find . -type f -print0; fi) |
    while IFS= read -r -d '' f; do
        mkdir -p "$tgt/$(dirname "$f")"; mv -f "$st/$f" "$tgt/$f"
    done
}
fail=0
while true; do
    ok=1; changed=0; since=$(( $(cat "$STAMP") - 120 ))
    now=$(timeout 60 $SSH "date +%s") || ok=0
    if [ $ok = 1 ]; then
        SR=$R/.staging; SK=$K/.staging; rm -rf -- "$SR" "$SK"; mkdir -p "$SR" "$SK"
        timeout 900 $SSH "cd /workspace/results_r3 && tar czf - --warning=no-file-changed ." | tar xzf - -C "$SR"
        st=("${PIPESTATUS[@]}"); [[ "${st[0]}" =~ ^[01]$ ]] && [ "${st[1]}" = 0 ] || ok=0; [ "${st[0]}" = 1 ] && changed=1   # 1 = changed while read
        timeout 1800 $SSH "cd /workspace/ckpt_r3 2>/dev/null && find . -type f ! -name '*.tmp' -newermt @$since -print0 | tar czf - --warning=no-file-changed --null -T -" \
            | tar xzf - -C "$SK"
        st=("${PIPESTATUS[@]}"); [[ "${st[0]}" =~ ^[01]$ ]] && [ "${st[1]}" = 0 ] || ok=0; [ "${st[0]}" = 1 ] && changed=1   # 1 = changed while read
        if [ $ok = 1 ] && [ $changed = 0 ]; then install_from "$SR" "$R"; install_from "$SK" "$K"; echo "$now" > "$STAMP"
        elif [ $ok = 1 ]; then   # a file changed while tar read it: install only the append-only logs (a valid prefix); files
            install_from "$SR" "$R" logs; install_from "$SK" "$K" logs   # rewritten in place wait for the next round (stamp kept)
            ts "a file changed during the copy: installed *.jsonl / *.log only this round"
        fi
        rm -rf -- "$SR" "$SK"
    fi
    if [ $ok = 1 ]; then
        fail=0; ts "copied (checkpoint files newer than $(date -u -d @"$since" +%T))"
        if grep -q "REFINER3 DONE" "$R/logs/pipeline.log" 2>/dev/null; then ts "pipeline done"; exit 0; fi
        alive=$(timeout 60 $SSH "pgrep -f '[r]un_refiner3.sh' > /dev/null && echo yes || echo no")   # [r]: not this ssh command itself
        [ "$alive" = no ] && ts "!!!!! PIPELINE NOT RUNNING on the pod and no 'REFINER3 DONE' in its log: check it !!!!!"
        newest=$(timeout 60 $SSH "find /workspace/results_r3/logs /workspace/ckpt_r3 -type f \( -name '*.log' -o -name 'train_log.jsonl' -o -name 'preds_*.jsonl' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -1" \
                 2>/dev/null | cut -d. -f1)
        waiting=$(tail -1 "$R/logs/pipeline.log" 2>/dev/null | grep -c "waiting for")
        if [ -n "$newest" ] && [ "$waiting" = 0 ] && [ $(( now - newest )) -gt $(( STALL_MIN * 60 )) ]; then
            ts "!!!!! STALL: no log on the pod advanced for $(( (now - newest) / 60 )) min !!!!!"
        fi
    else
        fail=$((fail + 1)); ts "copy failed ($fail); local files left unchanged"
        [ $fail -ge "$MAX_FAIL" ] && ts "!!!!! POD UNREACHABLE for $fail consecutive rounds (stopped?); still retrying !!!!!"
    fi
    sleep "$INTERVAL"
done
