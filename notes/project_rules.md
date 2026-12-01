# Project rules

The hard rules the project was run under, with the amendments decided during the project. Code comments and notes
that cite "CLAUDE.md rule N" or "hard rule N" refer to rule N below (the rules were originally kept in a local
instructions file of that name, which is not part of the repository).

1. **Gemma's weights stay frozen.** Only merger parameters train. Every training script must assert this and print the trainable parameter count (expected ~0.5M per arm, matched across trained arms).
   - *Amendment (2026-11-06, user decision):* the vision projector `model.embed_vision` (1.97M params) may also train, as in VisionZip‡'s efficient tuning. The vision tower and LLM stay frozen. Any arm that trains the projector must say so in its name and log, and the training teacher must use a frozen copy of the original projector.
2. **Step-0 equivalence before any training.** Every merger must produce outputs equal to plain k×k average pooling at init (bf16 tolerance, e.g. max abs diff < 1e-3; use fp32 for the check if needed). `scripts/01_step0_equivalence.py` must pass for each arm.
3. **Arms differ only in the merger.** Same data manifest, steps, LR, schedule, batch size, input resolution and seed. Configs in `configs/` may differ only in the `merger:` block (and `window`/`tokens` for the 4×4 arm).
4. **No test leakage.** Train splits only. Deduplicate training images against every eval set (OCRBench v2, OmniDocBench, DocVQA val, ChartQA test, TextVQA val, InfoVQA val, MMStar, POPE, MMMU-Pro, RefCOCO val) by image hash. Save the dedup report.
5. **Non-thinking mode everywhere** (teacher generation, evaluation, latency). Thinking adds tokens and corrupts latency comparisons.
6. **Set `max_soft_tokens` explicitly on every processor call.** The processor appears to mutate its defaults (`images_kwargs.update(kwargs)`), so a per-call override can leak into later calls.
7. **Budget cap: $50 total on RunPod.** Before any paid run:
   - run a 1K-sample dry run (free GPU if possible),
   - measure samples/sec,
   - recompute the cost and write it to `notes/budget.md`,
   - stop and ask the human before launching anything over ~$5.
   - *Amendment (2026-11-17, user decision):* cap raised to about $65 for the paper experiment set P1–P5 (`notes/decisions.md`). The dry-run, estimate and ask-above-$5 steps still apply to anything outside that set.
   - *Amendment (2026-11-18, user decision):* "budget is bendable if money can be used on a real novelty check." Runs that directly test a candidate novelty are not blocked by the cap; the rule-before-results, dry-run and cost-estimate steps still apply, and every cost goes to `notes/budget.md`.
8. **Checkpoint every 15–30 minutes** on paid GPUs (Community Cloud has no SLA). Merger checkpoints are tiny (~2 MB); save them off-pod (HF Hub or download).
9. **Never state an architecture fact as verified unless you checked it in code or config.** Record verified facts in `notes/gemma4_internals.md` with file path and line numbers.
