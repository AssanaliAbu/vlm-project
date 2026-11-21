#!/usr/bin/env bash
# Local watcher for refiner run 4 (one rung per pipeline). Same copy mechanics as watch_refiner3.sh (one tar into a staging
# folder, installed file by file only if ssh and tar both succeeded; checkpoints incrementally by modification time; a round in
# which a file changed while being read installs only the append-only *.jsonl / *.log), plus:
#   * DONE is counted only in the part of the pipeline log written after the LAST "REFINER4 LAUNCH <id>" line (every start of
#     run_refiner4.sh writes one, and the launch command appends to the log), so a DONE line left by an earlier attempt is never
#     taken for the end of a relaunched pipeline (run 3's watcher exited on such a stale line);
#   * a "REFINER4 DONE (FAILED)" after the last launch does not end the watcher: it prints a loud line and keeps watching for a
#     relaunch (a new LAUNCH id); only a successful DONE of the current launch ends it;
#   * health: "PIPELINE NOT RUNNING" if run_refiner4.sh is gone before DONE, "STALL" if no log advanced for STALL_MIN minutes
#     (not while waiting for GO).
#   CKPT=lean copies only resume.pt / resume.json / plan.json / *_final.pt / best/ / logs from the checkpoint folder (default:
#   everything, as run 3).
#   nohup bash scripts/watch_refiner4.sh HOST PORT RUNG > /tmp/watch_refiner4_RUNG.log 2>&1 &
set -u
# state of the CURRENT launch in a pipeline log: prints "<launch id> <none|ok|failed>"
launch_state() {
    awk '/REFINER4 LAUNCH /{id=$3; st="none"} /REFINER4 DONE \(FAILED\)/{if (id != "") st="failed"; next} /REFINER4 DONE/{if (id != "") st="ok"}
         END {print (id == "" ? "-" : id), (id == "" ? "none" : st)}' "$1" 2>/dev/null || echo "- none"
}
if [ "${1:-}" = "--launch-state" ]; then launch_state "$2"; exit 0; fi   # test hook
HOST=$1; PORT=$2; RUNG=$3; INTERVAL=${INTERVAL:-300}; MAX_FAIL=${MAX_FAIL:-6}; STALL_MIN=${STALL_MIN:-20}; CKPT=${CKPT:-all}
cd "$(dirname "$0")/.."
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes root@$HOST"
PRES=/workspace/results_r4_rung$RUNG; PCK=/workspace/ckpt_r4_rung$RUNG
R=outputs/results/refiner_run4/rung$RUNG; K=outputs/ckpt_refiner4/rung$RUNG; mkdir -p "$R" "$K"
STAMP=$K/.last_copy_epoch; [ -s "$STAMP" ] || echo 0 > "$STAMP"
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
install_from() {
    local st=$1 tgt=$2 only=${3:-all}
    (cd "$st" && if [ "$only" = logs ]; then find . -type f \( -name '*.jsonl' -o -name '*.log' \) -print0; else find . -type f -print0; fi) |
    while IFS= read -r -d '' f; do
        mkdir -p "$tgt/$(dirname "$f")"; mv -f "$st/$f" "$tgt/$f"
    done
}
FILTER="! -name '*.tmp'"
[ "$CKPT" = lean ] && FILTER="! -name '*.tmp' \( -name resume.pt -o -name resume.json -o -name plan.json -o -name '*_final.pt' -o -path '*/best/*' -o -name '*.jsonl' -o -name summary.json \)"
fail=0; warned=""
while true; do
    ok=1; changed=0; since=$(( $(cat "$STAMP") - 120 ))
    now=$(timeout 60 $SSH "date +%s") || ok=0
    if [ $ok = 1 ]; then
        SR=$R/.staging; SK=$K/.staging; rm -rf -- "$SR" "$SK"; mkdir -p "$SR" "$SK"
        timeout 900 $SSH "cd $PRES && tar czf - --warning=no-file-changed ." | tar xzf - -C "$SR"
        st=("${PIPESTATUS[@]}"); [[ "${st[0]}" =~ ^[01]$ ]] && [ "${st[1]}" = 0 ] || ok=0; [ "${st[0]}" = 1 ] && changed=1
        timeout 1800 $SSH "cd $PCK 2>/dev/null && find . -type f $FILTER -newermt @$since -print0 | tar czf - --warning=no-file-changed --null -T -" \
            | tar xzf - -C "$SK"
        st=("${PIPESTATUS[@]}"); [[ "${st[0]}" =~ ^[01]$ ]] && [ "${st[1]}" = 0 ] || ok=0; [ "${st[0]}" = 1 ] && changed=1
        if [ $ok = 1 ] && [ $changed = 0 ]; then install_from "$SR" "$R"; install_from "$SK" "$K"; echo "$now" > "$STAMP"
        elif [ $ok = 1 ]; then
            install_from "$SR" "$R" logs; install_from "$SK" "$K" logs
            ts "a file changed during the copy: installed *.jsonl / *.log only this round"
        fi
        rm -rf -- "$SR" "$SK"
    fi
    if [ $ok = 1 ]; then
        fail=0; ts "copied (checkpoint files newer than $(date -u -d @"$since" +%T))"
        read -r lid lst <<< "$(launch_state "$R/logs/pipeline.log")"
        if [ "$lst" = ok ]; then ts "pipeline done (launch $lid)"; exit 0; fi
        if [ "$lst" = failed ]; then
            [ "$warned" = "$lid" ] || ts "!!!!! PIPELINE FAILED (launch $lid): see $R/logs/pipeline.log; still watching for a relaunch !!!!!"
            warned=$lid
        else
            alive=$(timeout 60 $SSH "pgrep -f '[r]un_refiner4.sh' > /dev/null && echo yes || echo no")
            [ "$alive" = no ] && ts "!!!!! PIPELINE NOT RUNNING on the pod (launch $lid) and no DONE after its LAUNCH line: check it !!!!!"
            newest=$(timeout 60 $SSH "find $PRES/logs $PCK -type f \( -name '*.log' -o -name 'train_log.jsonl' -o -name 'preds_*.jsonl' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -1" \
                     2>/dev/null | cut -d. -f1)
            waiting=$(tail -1 "$R/logs/pipeline.log" 2>/dev/null | grep -c "waiting for")
            if [ -n "$newest" ] && [ "$waiting" = 0 ] && [ $(( now - newest )) -gt $(( STALL_MIN * 60 )) ]; then
                ts "!!!!! STALL: no log on the pod advanced for $(( (now - newest) / 60 )) min !!!!!"
            fi
        fi
    else
        fail=$((fail + 1)); ts "copy failed ($fail); local files left unchanged"
        [ $fail -ge "$MAX_FAIL" ] && ts "!!!!! POD UNREACHABLE for $fail consecutive rounds (stopped?); still retrying !!!!!"
    fi
    sleep "$INTERVAL"
done
