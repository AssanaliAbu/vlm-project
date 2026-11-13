# Budget ledger (cap: $50 total on RunPod)

Rates come from the RunPod catalog read at the time each resource was created.

## Resources

| Date | Pod id | GPU / cloud / DC | Rate | Purpose | Status |
|---|---|---|---|---|---|
| 2026-11-05 | 788aei08o78hc5 (`vlm-gemma4-dev`) | RTX A5000 24 GB / Secure / CA-MTL-1 | $0.27/hr GPU + 50 GB persistent volume disk | Dev box: env setup, milestone-1 internals, Arm A smoke test, Arm B/P pilots + B re-run (E4B doesn't fit the local 6 GB GPU) | **stopped 2026-11-06 ~18:29 UTC** (from inside via `runpodctl stop pod`; volume disk kept, bills at the stopped rate) |
| 2026-11-13 | a0yxwgdp9xwmh8 (`vlm-qwen-gate`) | RTX 4090 24 GB / Secure | $0.89/hr GPU + 60 GB persistent volume disk | Qwen2.5-VL-7B gate (RTX 5090 was over the $1.30 cap at $1.39; Community had none) | running since 05:26 UTC; stops itself 30 min after the run ends |
| 2026-11-12 | rlk1vxmd416i7j (`vlm-gemma4-g2`) | RTX 5090 32 GB / Community | $0.69/hr GPU + 40 GB persistent volume disk | G2 attention-selector test (fastest type in stock under the $1.30/hr cap; Secure 5090 was $1.39) | running since 19:30 UTC; stops itself 30 min after the run ends |
| 2026-11-12 | sl1cuffq015q1g (`vlm-gemma4-g1`) | L40S 48 GB / Secure / EUR-IS-2 | $1.09/hr GPU + 40 GB persistent volume disk | G1 mixed-token oracle test (fastest type in stock under the $1.30/hr cap) | running since 17:07 UTC; pipeline stops it on exit |
| 2026-11-10 | 9yaespnw20v7jv (`vlm-gemma4-pilot`) | A40 48 GB / Secure / EU-SE-1 | $0.59/hr GPU + 50 GB persistent volume disk | Hybrid pilot (step-0, latency, arms H and Bwide). Replaces the A5000 pod, which could not restart | running since 03:53 UTC; pipeline stops it on exit |

## Spend estimates

| Item | Estimate | Actual |
|---|---|---|
| Dev / setup pod, ~4 h | ~$1.10 | — |
| Arm A test, full InfoVQA val (2,801) + DocVQA val (5,349) × 4 settings, HF generate bs1 on A5000. Measured 1.71 s/question (4 gens) over the first 100 → InfoVQA ≈ 80 min (~$0.36), DocVQA ≈ 2.5 h (~$0.69) | ~$1.05 | — |

## Notes

- 2026-11-05: Paid dev pod used for debugging, a deliberate exception to CLAUDE.md's "debug on free GPUs" (the user asked for RunPod; cost is well under the $5 ask-first threshold). **Stop the pod when idle**: a running pod bills even when nothing runs on it.
- 2026-11-06: Pipeline finished 09:36 UTC; the pod then sat **idle ~9 h (~$2.40 wasted)** before being stopped at ~18:29 UTC. Running total ≈ $6 (≈$3 by 06:30 UTC + ~12 h × $0.27); confirm against RunPod billing. Fix: end every pod pipeline script with `runpodctl stop pod $RUNPOD_POD_ID` (CLAUDE.md workflow rule). The key/ID are in `/proc/1/environ`, not the SSH session's env.
- 2026-11-10: **Hybrid pilot estimate** (A5000, $0.27/hr): step-0 + latency ~15 min; 2 arms × (train ~36 min at ~1.9 samples/s + full-val eval ~70 min) ≈ 3.5 h; pod start + smoke test ~20 min → **~4 h ≈ $1.10**. Under the $5 ask-first line. Smoke test (40 samples train, 20-item eval) runs first and its samples/s is checked against this estimate. Pipeline stops the pod on exit.
- 2026-11-10: A5000 unavailable → pilot moved to an A40 at $0.59/hr; revised estimate ~4.5 h incl. setup ≈ **$2.70** (user approved). First setup attempt failed at unpacking (tar ownership), ~2 min lost. The stopped A5000 pod's 50 GB disk still bills at the stopped rate until deleted.
- 2026-11-10 04:26 UTC: hybrid pilot pipeline launched (commit `199cebb`). Smoke test measured 1.55 train samples/s and 0.70 s per eval question on the A40 → 2×43 min training + 2×95 min eval + 20 min ≈ **4.9 h ≈ $2.90**, plus ~35 min of setup and smoke before launch (≈ $0.35). Under the $5 ask-first line.
- 2026-11-12: **G1 mixed-token oracle test estimate.** About 450–500 located questions × 16 generations plus 2 full ViT passes each; on an A40 about 45 min, less on a faster card; OCR on pod CPUs about 15 min; setup and smoke test about 20 min. **About 1.3–1.5 h at ≤ $1.30/hr ≈ $1.50–2.00.** Under the $5 ask-first line; the user approved the run. The pipeline stops the pod on exit (10 min grace for copying results).
- 2026-11-12: pod `788aei08o78hc5` (A5000) no longer appears in the pod list; `9yaespnw20v7jv` (A40) is still EXITED and its 50 GB disk still bills at the stopped rate.
- 2026-11-12 18:21 UTC: **about 1 h of pod time (≈ $1.10) lost with the GPU idle.** The first G1 pipeline ran OCR before the GPU test, and OCR on the pod took about 60 s per page (laptop: 3.4 s): the container sees 128 cores but has a 15.3-CPU quota (`/sys/fs/cgroup/cpu.max`), and onnxruntime started one thread per visible core. Fixed in commit `d417b84`: 8 OCR threads, OCR in the background, GPU test started at once in two resuming passes. Revised G1 total: about $2.50–3.00. Lesson: time every pipeline step on the pod in the smoke test, CPU steps included, and never put a CPU-only step in front of an idle paid GPU.
- 2026-11-12: G1 actual: pod `sl1cuffq015q1g` ran 17:08–19:24 UTC, 2 h 16 min ≈ **$2.46** (about $1.10 of it idle during the slow OCR). It stopped itself; a restart 1 minute later failed (host GPU taken). Its 40 GB disk bills at the stopped rate until deleted; all results are in the repo (commit `7385fbc`).
- 2026-11-12: **G2 attention-selector estimate:** 486 questions × (1 attention pass + 10 generations) ≈ 4–5 s/question ≈ 40 min, plus setup and smoke ≈ 15 min, plus up to 30 min of grace after the run → about 1–1.5 h at ≤ $1.30/hr ≈ **$1.20–1.90**. Under the $5 line; user approved ("go").
- 2026-11-12 20:55 UTC: pod `rlk1vxmd416i7j` (RTX 5090, $0.69/hr) so far: G2 + G2b + setup ≈ 1.4 h ≈ **$1.00**. Full-validation run launched: measured 2.0 s/question with three settings in the smoke test, two settings kept → about 1.65 s × 8,150 ≈ 3.7 h ≈ **$2.60**, plus 30 min grace. Under the $5 line. Running total for the project ≈ $12 before today + $2.46 (G1) + about $3.9 (this pod, when done) ≈ **$18–19 of $50**.
- 2026-11-12 23:55 UTC: full-validation run took 2 h 50 min (1.24 s/question, faster than estimated). Pod `rlk1vxmd416i7j` total if it stops at 00:15 UTC as scheduled: 19:30 → 00:15 = 4.75 h × $0.69 ≈ **$3.28** for G2, G2b and the full-validation run. Project total ≈ $12 before 2026-11-12 + $2.46 (G1) + $3.28 ≈ **$17.7 of $50**, plus stopped-disk charges for three stopped pods.
- 2026-11-13 00:15 UTC: pod `rlk1vxmd416i7j` stopped itself as scheduled (status EXITED confirmed). No pod is running. Three stopped pods still bill for their disks: `9yaespnw20v7jv` (50 GB), `sl1cuffq015q1g` (40 GB), `rlk1vxmd416i7j` (40 GB).
- 2026-11-13: **Qwen gate estimate:** calibration on 250 located DocVQA questions (about 20 min) + six lmms-eval runs on about 1,191 questions each (full, low, two attention crops, two random crops; about 75 min) + setup, model download and smoke test (about 30 min) ≈ 2–2.5 h at ≤ $1.30/hr ≈ **$1.50–3.00**. Under the $5 line; user asked for the Qwen comparison. The full six-benchmark table (about $12–20) needs a separate go.
- 2026-11-13 06:45 UTC: Qwen pod `a0yxwgdp9xwmh8` ran 80 min before the gate started (≈ **$1.17**): three setup attempts (two PyPI network failures, one bug in `pod_setup_qwen.sh`) and three smoke-test rounds. Gate itself: about 1.5–2 h ≈ $1.35–1.80 plus 30 min grace → **about $3.2–3.6 for this pod**, above the $1.50–3.00 estimate. Lessons: test setup scripts for `set -e` + `grep` exit codes; a smoke test of every pipeline step before the first paid minute is not possible for code that needs the pod, so keep the first smoke test tiny.
- 2026-11-13 09:00 UTC: Qwen pod `a0yxwgdp9xwmh8`: 05:26 → 09:18 UTC (scheduled self-stop) = 3.87 h × $0.89 ≈ **$3.44** for the gate, of which about $1.2 was setup failures and smoke tests and about $1.2 the invalid eager pass. Project total ≈ $17.7 + $3.4 ≈ **$21 of $50**; about $29 left.
- 2026-11-13 09:18 UTC: pod `a0yxwgdp9xwmh8` stopped itself as scheduled (status EXITED confirmed). No pod is running. Four stopped pods still bill for their disks (50 + 40 + 40 + 60 GB) until deleted.
