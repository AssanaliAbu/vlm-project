# Retrofitting Learned Token Merging to a Frozen Edge VLM (Gemma 4 E4B)

One-semester research project. Can a tiny (<1M-parameter), zero-initialized merger, trained for under $50 on a **frozen** Gemma 4 E4B, recover the fine visual detail that Gemma's parameter-free 3×3 average pooling throws away, and let the model run on **fewer visual tokens** at similar OCR/document accuracy?

---

## Motivation

- Edge VLMs (Gemma 4 E2B/E4B, LFM2.5-VL, MiniCPM-V, Qwen3.5 small) spend most of their prefill cost on visual tokens.
- When visual tokens are compressed, **OCR and fine-detail tasks break first** (UniPruneBench, HEED, Feather the Throttle).
- Gemma 4 compresses with **parameter-free 3×3 average pooling** followed by a single linear projector. It's an obvious place where glyph-level detail gets blurred.
- Prior work (LLaVA-UHD v3) showed content-adaptive pooling helps when a model is **trained end-to-end on ~20M samples**. Nobody has tested whether it can be **retrofitted cheaply to a frozen, already-deployed** edge model. That gap is this project.

## Research questions

- **RQ1 (diagnosis):** Where in Gemma 4 E4B's vision path is fine-grained information (characters, digits, sub-window position) lost: the encoder, the 3×3 average pool, or the projector? How does that change with token budget?
- **RQ2 (method):** Can a <1M-parameter zero-initialized merger trained on a frozen Gemma 4 recover that information at 4× fewer visual tokens? Does it need access to the patches *before* pooling?
- **RQ3 (architecture):** At equal parameters, does a **CNN** merger or a **Transformer** (attention) merger recover detail better?
- **RQ4 (efficiency):** Does "keep resolution and merge smarter" beat Google's "downscale and pool" on accuracy vs. **measured** latency?

## Method

### Gemma 4 E4B vision path (stock)

```
image → resize (aspect kept, sides multiple of 48 px, ≤ budget×9 patches)
      → patch embed: 16×16 px → Linear(768→768) + learned x/y position tables
      → ViT encoder: 16 layers, 768-d, 12 heads, axial 2D RoPE (~150M params)
      → Gemma4VisionPooler: 3×3 average pool by position, × sqrt(768)  [no params]
      → embed_vision: RMSNorm (no scale) → Linear(768→2560)            [~2M params]
      → <boi> + N soft tokens + <eoi> into the LLM sequence
```

Supported budgets: 70 / 140 / 280 / 560 / 1120 tokens (tokens = patches ÷ 9).

### Our modification

The input resolution is held **fixed** (decided by the week-1 latency go/no-go; default is the 560-budget resolution, ~5,040 patches) and the merge window is enlarged (6×6 → 140 tokens). A trainable merger reads the **unpooled** ViT patches and adds a **zero-initialized residual** to the pooled tokens:

```
out = avgpool_k×k(patches) + W_o · branch(patches)      # W_o = 0 at init
```

At step 0 the model is exactly "Gemma with k×k average pooling", and training can only add what averaging loses. Gemma's weights are never changed.

### Arms

| Arm | Merger | Tokens | Trained | Purpose |
|---|---|---|---|---|
| Stock-70/140/280/560 | Google's (downscale + 3×3 avg) | 70–560 | No | Reference speed/accuracy curve |
| A | 6×6 avg at fixed res | 140 | No | How much plain averaging loses |
| B | 6×6 avg + post-pool MLP (sees only the average) | 140 | Yes | Control: is extra capacity enough? |
| CA | LLaVA-UHD v3 content-adaptive pooling, retrofitted | 140 | Yes | Prior-work design |
| Conv | 6×6 avg + CNN branch (C-Abstractor / LDP style) | 140 | Yes | CNN family (RQ3) |
| **Attn (ours)** | 6×6 avg + attention-pool branch | 140 | Yes | Transformer family (RQ2/RQ3) |
| Best@4×4 | Winner of Conv/Attn at 4×4 window | ~315 | Yes | Second point on our speed/accuracy curve |

All trained arms: same data, steps, LR, schedule, and a matched parameter count (~0.5M), 1 seed.

## Data

**Training (~30K images, same mix for every arm):**

| Part | Share | Source |
|---|---|---|
| Teacher transcriptions | ~65% (~20K images) | Stock E4B at 560 tokens (non-thinking) writes full transcriptions/descriptions of images from the **train splits** of DocVQA, TextVQA, ChartQA, InfoVQA (balanced by type). Sequence-level distillation. |
| Labeled QA | ~20% (~6K) | ~1.5K each from DocVQA / TextVQA / ChartQA / InfoVQA train splits |
| General | ~15% (~4K) | Random slice of LLaVA-665K (no regression on everyday images) |

Scaling sweep: 10K subset (same proportions) vs 30K, attention arm only.

**Probe data (separate, never used to train the merger):** synthetic rendered characters, digits and position grids with controlled glyph size and density.

**Leakage rules:** train splits only; deduplicate against OCRBench v2 and all eval sets by image hash.

## Evaluation

| Role | Benchmarks |
|---|---|
| Headline, held-out | OCRBench v2, OmniDocBench 1.5 (~300-page subset) |
| Headline, in-domain | DocVQA val, ChartQA test, TextVQA val, InfoVQA val |
| No regression | MMStar, POPE, MMMU-Pro |
| Optional | RefCOCO val |

- **Latency:** time-to-first-token (TTFT), batch size 1, same GPU, warm-up runs, median of ≥20 runs.
- **Statistics (1 seed):** paired bootstrap 95% CIs, McNemar's test on exact-match tasks, a pre-registered "≥1 point" threshold for calling a difference real.
- **Harness sanity check:** stock E4B should roughly reproduce MMMU-Pro ≈ 52.6 (Google model card), DocVQA ≈ 87.4 and OCRBench v2 ≈ 48.7 (Liquid AI's comparison table).

**Key figure:** OCRBench v2 vs measured TTFT: the stock curve vs our curve.

## Probes (RQ1)

Linear probes for character identity, digit identity, sub-window position and smallest readable glyph size, at:

1. ViT output (before pooling)
2. after the pool (stock 3×3, 6×6, and 6×6 + each merger)
3. after the projector (LLM input)

They include control tasks and an MLP-probe ceiling, so "not linearly decodable" isn't confused with "lost". Features are extracted on free GPUs; probes are fitted on CPU.

## Budget (RunPod, Community H100 at ~$2.69/hr, estimates)

| Step | GPU-hours | ≈ Cost |
|---|---|---|
| Probes | 0 (free tier) | $0 |
| Teacher transcriptions | ~1 | ~$3 |
| Training (5 arms + 10K sweep) | ~5 | ~$13 |
| Evaluation (~10 settings, OmniDocBench subset) | ~5–6 | ~$15 |
| Latency + probes on merger outputs | ~0.7 | ~$2 |
| Buffer (+30%) | ~3.5 | ~$9 |
| Storage (stream from HF Hub) | — | ~$2–5 |
| **Total** | **~15** | **~$45 (cap: $50)** |

**Fallback:** Gemma 4 E2B has the identical vision encoder and pooling and roughly half the LLM cost.

## Timeline (presentation in weeks 13–14)

| Weeks | Milestone |
|---|---|
| 1–3 | Environment, Gemma internals verified, step-0 equivalence test, latency go/no-go, probes |
| 4–7 | Training mix + teacher transcriptions, all training runs |
| 8–10 | Evaluation, latency, probes on merger outputs, statistics |
| 11–12 | **Results frozen**, slides, rehearsal (10 min + 5 min Q&A) |
| 13–14 | Presentation (PDF on Moodle; include a "who did what" slide) |

## Repository layout

```
gemma4-token-merger/
├── README.md
├── CLAUDE.md                 # instructions for the coding agent
├── requirements.txt
├── configs/                  # one YAML per arm; arms differ only in `merger:`
├── src/merger/
│   ├── modules.py            # A, B, CA, Conv, Attn merger modules
│   └── patch_gemma.py        # hooks Gemma4VisionPooler + processor token count
├── scripts/
│   ├── 00_env_check.py
│   ├── 01_step0_equivalence.py
│   ├── 02_latency_gonogo.py
│   ├── 03_make_probe_data.py
│   ├── 04_extract_features.py
│   ├── 05_fit_probes.py
│   ├── 06_build_train_mix.py
│   ├── 07_teacher_generate.py
│   ├── 08_train.py
│   ├── 09_eval.py
│   └── 10_stats.py
├── notes/
│   ├── gemma4_internals.md   # verified facts with file:line references
│   ├── decisions.md          # every design decision + why
│   ├── results_log.md        # every run: config, data hash, metrics
│   └── budget.md             # spend ledger
├── data/                     # gitignored
└── outputs/                  # gitignored
```

## References (starting list)

1. Liu et al. *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5). arXiv:2310.03744
2. McKinzie et al. *MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training*. arXiv:2403.09611
3. Cha et al. *Honeybee: Locality-enhanced Projector for Multimodal LLM*. arXiv:2312.06742
4. Chu et al. *MobileVLM V2* (LDP projector). arXiv:2402.03766
5. Yao et al. *Dense Connector for MLLMs*. arXiv:2405.13800
6. *To Preserve or To Compress: An In-Depth Study of Connector Selection in MLLMs*. arXiv:2410.06765
7. *LLaVA-UHD v3: Progressive Visual Compression for Efficient Native-Resolution Encoding*. arXiv:2511.21150
8. *LLaVA-UHD v4: What Makes Efficient Visual Encoding in MLLMs?* arXiv:2605.08985
9. *Lost in Embeddings: Information Loss in Vision-Language Models*. arXiv:2509.11986
10. *Detached Skip-Links and R-Probe for MLLM OCR*. arXiv:2603.20020
11. *Can Visual Input Be Compressed? A Visual Input Token Compression Benchmark*. arXiv:2511.02650
12. Chen et al. *FastV: An Image is Worth 1/2 Tokens After Layer 2*. arXiv:2403.06764
13. *HEED: Density-Weighted Residual Alignment for Hybrid VLM Distillation*. arXiv:2605.17093
14. Google. *Gemma 4 Technical Report*. arXiv:2607.02770
15. Liquid AI. *LFM2 Technical Report*. arXiv:2511.23404
16. *Qwen3-VL Technical Report*. arXiv:2511.21631
17. *Seeing is Free, Speaking is Not* (edge energy of visual tokens). arXiv:2607.09520
18. Cai et al. *Matryoshka Multimodal Models*
19. OCRBench v2 and OmniDocBench (benchmark papers)

Verify each citation's exact title and authors before the final slides.