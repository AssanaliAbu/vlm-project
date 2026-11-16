#!/usr/bin/env bash
# Plan change 2026-11-16 (user): run only step 3a and Run A, then stop. The running driver
# (scripts/run_run2.sh, STAGES "3a next A B C") is not edited; this watchdog runs beside it:
#   1. when the CPU jobs are done (large mix built), /workspace/data/mix_32k is pointed to an empty
#      folder (the mix itself stays in /workspace/mix_32k_store), so the driver's Run B stage can
#      only reach its "waiting for mix_32k" loop and never starts training;
#   2. when the driver logs that wait (i.e. Run A's last evaluation has ended), the driver is killed
#      with SIGKILL during its sleep (between stages, no job running; SIGKILL skips its exit trap);
#   3. GRACE seconds later the pod is stopped (time to copy results off), unless STOP=0.
#   setsid nohup bash scripts/stop_after_runA.sh > /workspace/results_run2/logs/stop_after_runA.log 2>&1 < /dev/null &
set -u
L=/workspace/results_run2/logs; GRACE=${GRACE:-1500}
ts() { echo "[$(date -u +%FT%TZ)] $*"; }
ts "watchdog started"
until grep -q "CPU DONE" "$L/cpu.log" 2>/dev/null; do sleep 10; done
mkdir -p /root/local/mix_32k_hold
ln -sfn /root/local/mix_32k_hold /root/local/data/mix_32k
ts "large mix done; /workspace/data/mix_32k -> $(readlink /root/local/data/mix_32k); mix kept in /workspace/mix_32k_store"
until grep -q "waiting for mix_32k" "$L/pipeline.log" 2>/dev/null; do
    if grep -q "Run B: \|train runB\|PIPELINE DONE" "$L/pipeline.log" 2>/dev/null; then ts "UNEXPECTED: $(tail -1 "$L/pipeline.log")"; break; fi
    sleep 10
done
pid=$(pgrep -f 'bash scripts/run_run2[.]sh')
ts "Run A finished; killing driver pid(s) $pid; children: $(pgrep -P "${pid:-0}" | tr '\n' ' ')"
for p in $pid; do pkill -KILL -P "$p"; kill -KILL "$p"; done
sleep 2
ts "driver alive after kill: $(pgrep -f 'bash scripts/run_run2[.]sh' || echo none); training processes: $(pgrep -f 'python scripts/4[2]_train' || echo none)"
if [ "${STOP:-1}" = "1" ]; then
    sleep "$GRACE"
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
    ts "stopping pod"; runpodctl stop pod "$RUNPOD_POD_ID"
fi
