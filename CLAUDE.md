# CLAUDE.md: instructions for working in this repo

Read README.md first for the research goal, research questions, arms, data and evaluation plan. This file covers **how** to work here.

**Then read `notes/STATE.md`**: the current findings, plan, running jobs and open decisions. It is the hand-over file for a session with no memory of earlier work; update it whenever a result lands, a decision is made or the plan changes, and commit it.

## Project in one paragraph

We retrofit a tiny trainable merger onto a **frozen** Gemma 4 E4B (`google/gemma-4-E4B-it`, `model_type: gemma4`). At a fixed input resolution we enlarge the vision pooling window (3×3 → 6×6, i.e. 560 → 140 tokens). The merger reads the unpooled ViT patches and adds a **zero-initialized residual** to the average-pooled tokens. We compare merger families (post-pool MLP, LLaVA-UHD v3 CA-pooling, CNN, attention) at equal data, steps and parameters, and measure accuracy vs real latency.

## Hard rules (never break these)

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

## Gemma 4 E4B vision path: what we believe (verify in milestone 1)

From `transformers` source and HF configs, read via summaries, so **verify each item** and mark it ✅ or ❌ in `notes/gemma4_internals.md`:

- `vision_config`: hidden 768, intermediate 3072, 16 layers, 12 heads, `patch_size` 16, `pooling_kernel_size` 3, `default_output_length` 280, `position_embedding_size` 10240, `use_clipped_linears` true, `standardize` false. Top level: `vision_soft_tokens_per_image` 280. Text hidden size 2560.
- Patch embed: `Gemma4VisionPatchEmbedder`, `Linear(3*16*16, 768, bias=False)` plus learned x and y position tables (check: added or combined another way?).
- Positions: `Gemma4VisionRotaryEmbedding` (axial 2D RoPE) in attention. Padding patches have position −1.
- Pooler: `Gemma4VisionPooler` **inside** `Gemma4VisionModel` (`vision_tower.pooler`). It does parameter-free average pooling by patch position (`_avg_pool_by_positions`, `k = sqrt(in_len/out_len)`) and then scales by `sqrt(hidden_size)`. Output length = `num_patches // pooling_kernel_size**2`.
- Projector: `Gemma4MultimodalEmbedder` at `model.embed_vision`: RMSNorm with `with_scale=False` (`embedding_pre_projection_norm`) → `nn.Linear(768, 2560, bias=False)` (`embedding_projection`).
- Image processor: `Gemma4ImageProcessor`, `_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)`, `max_patches = max_soft_tokens * 9`, aspect-preserving resize with sides rounded down to multiples of 48 px, `do_normalize: false`.
- Sequence: `<boi>` + N image tokens + `<eoi>`. The processor computes N from `pooling_kernel_size`, so it **must** be updated for 6×6 / 4×4 windows.
- Video: 32 frames, 70 soft tokens/frame, mm:ss timestamps, no temporal pooling (not used in this project).

**Open questions to answer in milestone 1:**

- [ ] Number of decoder layers and the attention pattern (local/global?).
- [ ] How per-layer embeddings (PLE) treat image-token positions.
- [ ] Does `_avg_pool_by_positions` handle grids not divisible by k? What happens at 6×6 / 4×4 / 12×12?
- [ ] Exact pixel preprocessing (rescale only?).
- [ ] Where exactly to add the residual so it sits **before** the `sqrt(768)` scaling.
- [ ] Which `transformers` version is needed for `gemma4`.

## Implementation conventions

- Python 3.11, PyTorch, `transformers` (pin the version in `requirements.txt` once found). Plain scripts in `scripts/`, reusable code in `src/merger/`. No core logic in notebooks.
- **Grid:** choose input sizes whose patch grid divides by 12 on both sides (multiples of 192 px), so 3×3, 4×4, 6×6 and 12×12 windows all work on the same input.
- **Merger API:** every merger module takes `(patches[B, H, W, 768], positions)` and returns `[B, H/k, W/k, 768]`, *before* the `sqrt(768)` scale. The base path is always the k×k average. The trainable branch ends in a zero-initialized output layer (`W_o`, or a scalar gate α = 0).
- Mergers (target ~0.5M params each, matched):
  - `B`: `avg + W_o·MLP(avg)` (sees only the average).
  - `CA`: LLaVA-UHD v3 content-adaptive pooling: per-patch MLP on `[x_i; avg]` → channel-wise softmax weights over the window, MLP zero-init (equals average pooling at init).
  - `Conv`: `avg + W_o·ConvBranch(window)` (depthwise + pointwise convs over the k×k window, C-Abstractor/LDP style).
  - `Attn` (ours): `q = W_q·avg`, `k_i = W_k·x_i`, `v_i = W_v·x_i`, `avg + W_o·Σ softmax(q·k_i) v_i`; optionally a learned k×k slot-position bias as an ablation.
- **Training:** loss = next-token cross-entropy on teacher transcriptions + labeled answers (sequence-level distillation; no stored logits). The vision encoder runs online (caching ~7.7 MB/image of patch features is not worth it). bf16, gradient checkpointing if needed.
- **Logging (every run):** config, git hash, data manifest hash, seed, trainable param count, throughput, loss curve. Append a row to `notes/results_log.md`.
- **Evaluation:** prefer lmms-eval or VLMEvalKit with a custom model wrapper. Every arm uses the same prompts and answer parsing. Save per-item predictions (needed for the bootstrap and McNemar tests).
- **Latency:** batch size 1, same GPU, ≥5 warm-up runs, median of ≥20, report TTFT and the vision-encoder share separately.

## Workflow

- **Debug on free GPUs** (Colab/Kaggle T4, 16 GB). E4B (~16 GB in bf16, per-layer embeddings included) won't fit for training there, so use **Gemma 4 E2B** (same vision tower and pooling) or tiny subsets for logic tests.
- Paid GPU (RunPod Community H100) only for final, already-working runs. End job scripts by stopping the pod.
- Record every design decision with a one-line reason in `notes/decisions.md`.
- When something contradicts README.md or this file, stop and report it rather than silently changing the plan.

## Milestones

1. **Internals + go/no-go:** env check, verify the facts above, `patch_gemma.py`, step-0 equivalence, latency go/no-go (stock 140/280/560 vs Arm A at the fixed resolution), probe data and probes.
2. **Data + training:** dedup, training mix manifest, teacher transcriptions, 10K sweep, all arms.
3. **Evaluation:** harness sanity check vs known stock numbers, all arms, latency, probes on merger outputs, statistics.
4. **Freeze results:** figures, tables, slides.