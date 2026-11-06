# Budget ledger (cap: $50 total on RunPod)

Rates come from the RunPod catalog read at the time each resource was created.

## Resources

| Date | Pod id | GPU / cloud / DC | Rate | Purpose | Status |
|---|---|---|---|---|---|
| 2026-11-05 | 788aei08o78hc5 (`vlm-gemma4-dev`) | RTX A5000 24 GB / Secure / CA-MTL-1 | $0.27/hr GPU + 50 GB persistent volume disk | Dev box: env setup, milestone-1 internals, Arm A smoke test (E4B doesn't fit the local 6 GB GPU) | running |

## Spend estimates

| Item | Estimate | Actual |
|---|---|---|
| Dev / setup pod, ~4 h | ~$1.10 | — |
| Arm A test, full InfoVQA val (2,801) + DocVQA val (5,349) × 4 settings, HF generate bs1 on A5000. Measured 1.71 s/question (4 gens) over the first 100 → InfoVQA ≈ 80 min (~$0.36), DocVQA ≈ 2.5 h (~$0.69) | ~$1.05 | — |

## Notes

- 2026-11-05: Paid dev pod used for debugging, a deliberate exception to CLAUDE.md's "debug on free GPUs" (the user asked for RunPod; cost is well under the $5 ask-first threshold). **Stop the pod when idle**: a running pod bills even when nothing runs on it.
