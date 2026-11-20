# Related work: what the closest papers did, what they cost, what they left open

Read on 2026-11-12 from the arXiv HTML full texts by sub-agents (figures not read). Quotes are
the papers' own words. "Not stated" means the paper does not say. Anything not listed here is
not verified; see `notes/STATE.md` section 3 for the wider list.

## 1. VTC-Bench: "Are We Using the Right Benchmark" (arXiv 2510.07143v2, ACL 2026)
https://arxiv.org/html/2510.07143v2

- **Claim:** plain image downsampling often beats token compression methods on common benchmarks.
- **Compute:** evaluation only, "all the experiments are conducted based on one A800 GPU". No training.
- **Scale:** Qwen2-VL-7B and LLaVA-OV-7B. Benchmarks: GQA, MMBench (EN/CN), MME, POPE, MMStar,
  OCRBench, ChartQA. Methods: FastV, VisionZip, PruMerge+, DART, at 75% to 99% compression.
  DocVQA and InfoVQA are not evaluated. No learned (trained) compression method is studied.
- **Downsampling baseline:** bicubic resize before the model, token count matched by ratio.
- **Latency:** none in v2 (v1 had one figure). The vision encoder's cost is not accounted for.
- **Their explanation:** benchmark simplicity ("a substantial portion of samples ... can be
  correctly answered using only low-resolution global information"). No mechanism is given.
- **Limitations (their words):** "Dependence on a Single Base Model: The construction of the
  sample filtering mechanism is entirely dependent on Qwen2-VL."; "Single Criterion for
  Filtering"; "Limited Coverage of Methods".
- **Future work (their words):** "this framework will be extended to more base models that
  have great dynamic resolution support."
- **Open for us:** a model trained at several native budgets (Gemma 4); document benchmarks;
  real latency with the encoder's share; learned compressors (our arms B, P); a mechanism for
  why averaging features loses to downscaling (our F1, F2, F5).

## 2. CARES: Context-Aware Resolution Selector (arXiv 2510.19496v3, ACL 2026)
https://arxiv.org/html/2510.19496v3

- **Method:** a selector in front of any VLM picks the lowest sufficient input resolution from
  {384, 768, 1024} (continuous variant interpolates).
- **Compute:** GPUs and time not stated. Trains only a classifier head on a frozen, truncated
  SmolVLM-500M ("approximately 350M parameters"). 80K training samples (20K each from TextVQA,
  ChartQA, DocVQA, LLaVA-Multi), 6 epochs, batch 32. Labels need 3 target-VLM passes per sample
  (Granite-Vision), scored with ANLS, thresholds τ = 0.85, δ = 0.1.
- **Scale:** targets Granite-Vision 3.3-2B, InternVL3-8B, Qwen2.5-VL-72B, GPT-4o; 9 benchmarks
  incl. DocVQA, InfoVQA, ChartQA, OCRBench.
- **Latency:** TTFT on an H100, 100 DocVQA examples (e.g. Granite 2B: native 228.6 ms, CARES
  108.9 ms). Whether the 350M selector's own cost is included in the savings: not stated.
- **Limitations (their words):** "CARES depends on a frozen proxy VLM for low-resolution
  features"; "domains requiring extremely fine cues (e.g., dense OCR, medical imagery) may be
  under-allocated"; "We evaluate single-image, single-turn inputs only"; "We do not study ...
  detailed cost–latency trade-offs across hardware."
- **Future work (their words):** "multi-image, video, streaming, and joint resolution–tiling
  selection are left to future work".
- **Not in the paper:** an image-only vs question-aware ablation; any Gemma, edge or
  budget-trained model; a clear cross-domain test ("CARES was trained on document data").
- **Open for us:** no proxy model (reuse the target's own cheapest vision pass); end-to-end
  latency including the router; dense OCR as the main test; image-only (CNN) vs question-aware
  (Transformer) routers; an edge model with native budgets; train on one dataset, test on others.

## 3. PixelPrune (arXiv 2604.00886v1, OPPO)
https://arxiv.org/html/2604.00886

- **Method:** before the ViT, drop 32×32 px blocks that are exactly predictable from their
  left/upper/upper-left neighbours (τ = 0 is lossless). Kept tokens keep their original 2D
  coordinates. Image-only: the question is never used.
- **Compute:** training-free for documents. Optional distillation and from-scratch runs use
  32 NVIDIA H20 GPUs (not needed for the main result).
- **Scale:** Qwen3-VL 2B/4B/8B (NaViT-style encoder), 7 document benchmarks incl. DocVQA,
  InfoVQA, ChartQA, OCRBench; GUI and general benchmarks.
- **Latency:** measured (TTFT up to 3.0× faster on long documents, 4.2× on a GUI set), H20 GPUs.
  23–50% fewer tokens on documents at full accuracy.
- **Limitations (their words; no dedicated section):** "training-free pruning leaves a gap on
  grounding tasks"; "ChartQA is the most sensitive to τ ... fine-tuning with PixelPrune may be
  needed for such tasks under aggressive pruning."
- **Not in the paper:** Gemma, any edge model, question-aware selection, combination with
  resolution selection. Code: https://github.com/OPPO-Mente-Lab/PixelPrune (not inspected).
- **Open for us:** port the training-free idea to Gemma's position-indexed ViT as a second,
  complementary lever (route the budget, then drop blank blocks); question-aware variant.

## 4. VisionThink (arXiv 2507.13348v1)
https://arxiv.org/html/2507.13348

- **Method:** the model starts from a 1/4-resolution image and emits a tool call to request
  the 2× image; trained with reinforcement learning (GRPO) and an LLM judge.
- **Compute:** fine-tunes Qwen2.5-VL-7B with RL (batch 512, 16 sampled responses per prompt,
  20K to 130K samples). GPUs not stated. Out of reach for this project.
- **Limitations (their words):** "we focus on the setting of 2x resolution upscaling and at
  most two turns of conversations"; on ChartQA "the total number of image tokens used by
  VisionThink exceeds that of the baseline".
- **Future work (their words):** "incorporating more visual tools such as cropping";
  flexible resolution upscaling.
- **Not in the paper:** small or edge models, frozen models, native token budgets.

## 5. AwaRes: "Look Where It Matters" (arXiv 2603.16932v2)
https://arxiv.org/html/2603.16932 (appendix after A.3 read only via summary)

- **Method:** a policy answers from a low-res view or requests high-res crops from a fixed set
  of 10 regions; two prefill passes when it escalates (KV cache reused).
- **Compute:** LoRA (rank 8) on Qwen2.5-VL-7B, supervised then GRPO, about 50K samples. Labels
  come from a LLaMA-3.3-70B judge and a Qwen3-VL-235B grounder. Out of reach for this project.
- **Results (their Table 1, average of 6 benchmarks):** AwaRes 80.30 at 36% of tokens; full
  resolution 80.46; low resolution 73.39 at 25%; VisionThink 79.23 at 61%.
- **Limitations (their words):** "We evaluate a single VLM (Qwen2.5-VL-7B) and latency numbers
  are measured on a single NVIDIA H100-80GB GPU"; "fixed, discrete crop set"; label noise from
  the judge and grounder, not validated against humans.
- **Future work (their words):** "Extending the interface to continuous bounding boxes".

## 6. Dyna-ViT (CVPR 2026 Findings, Yeungnam University)
Read 2026-11-12 from the PDF the user supplied (8 pages; supplementary not available).

- **Method:** score each patch with a parameter-free proxy (L2 energy by default; Sobel or
  entropy in ablations), keep the top K% (K = 70 by default), gather those tokens with their
  positional embeddings and run an unmodified ViT. Patch embedding is still computed densely.
- **Compute:** "Single NVIDIA T4". Fine-tunes timm ViT-B/16 (ImageNet-21k pretrained) for
  5 to 10 epochs with the pruning in place; three seeds. Far below our scale.
- **Scale:** image classification only: a 5-class PASCAL VOC subset (3,875 training images),
  CIFAR-100, Tiny-ImageNet, all at 224×224. ImageNet-1k only in the supplementary. No VLM, no
  documents, no frozen-encoder evaluation in the main paper.
- **Efficiency:** training time per epoch on the T4 and GFLOPs (K = 70%: about 25% faster).
- **Limitations (their words):** "(i) Patch embeddings are still computed densely; (ii) K is
  fixed per dataset rather than adapted per image; (iii) the saliency proxy is task-agnostic;
  and (iv) dense-prediction benchmarks such as COCO or Cityscapes are not evaluated".
- **Future work (their words):** "We leave dense-prediction evaluation and broader task
  generalization to future work."
- **Our reading (not from the paper):** weak evidence. Its baselines look mis-tuned
  (DynamicViT at 46.0% on VOC and slower than the dense model on Tiny-ImageNet), and pruning
  "improving" Tiny-ImageNet by 2.8 points is unusual. The L2-energy proxy would rank blank white
  page regions as most salient, so it is the wrong proxy for documents; an edge or entropy
  score, or PixelPrune's exact-match rule, fits documents better.
- **Open for us:** per-image (and per-question) adaptive keep ratio; a task-aware selector;
  VLMs and documents. All three are things it lists as limitations.

## 6b. Not read
- DocKylin (arXiv 2406.19101), FastVLM, Honeybee, Cambrian-1, LLaVA-HR, Mini-Gemini: not read
  in this pass. Verify before citing details.

## 7. What this means for the project

| Their stated gap | What we already have or can do cheaply |
|---|---|
| VTC-Bench: one base model; wants "more base models that have great dynamic resolution support" | Gemma 4 E4B, trained at native budgets 70 to 1120 |
| VTC-Bench: no DocVQA / InfoVQA, no latency, encoder cost ignored | Full-val DocVQA + InfoVQA at three budgets; TTFT with the vision share (F5) |
| VTC-Bench: only training-free compressors; no mechanism | Trained compressors (arms B, P, hybrid) that also lose; F1/F2 on why |
| CARES: needs a 350M proxy VLM; its cost is not reported | Router on the target's own cheapest vision pass; end-to-end TTFT |
| CARES: dense OCR may be under-allocated; no image-only ablation; no edge model | Dense-OCR eval sets; CNN (image-only) vs Transformer (question-aware) routers; E4B |
| CARES: trained on document data, tested mostly in-domain | Train on one dataset, test on the others |
| PixelPrune: image-only, no Gemma/edge, not combined with resolution choice | Port the training-free rule to Gemma; route then prune |
| Dyna-ViT: keep ratio fixed per dataset, task-agnostic proxy, classification only | Per-question budget choice; question-aware router; VLM on documents |
| VisionThink, AwaRes: fine-tune a 7B LLM, two passes, one model, H100 only | Frozen model, tiny head, one up-front decision, edge-size model |

Affordability: Dyna-ViT (one T4), VTC-Bench (one GPU, evaluation only), PixelPrune's main result (training-free)
and a small-scale CARES-style router (frozen features, small head; labels = three budget passes
per training question) fit the $50 budget. VisionThink and AwaRes do not.

## 8. Is "take a cheap low-resolution look first, then decide" novel? No (checked 2026-11-12)

- **Classic vision, 2020–2021:** Glance and Focus Networks (NeurIPS 2020,
  https://papers.nips.cc/paper/2020/hash/1963bd5135521d623f6c29e6b1174975-Abstract.html): a
  low-resolution "glance" at the whole image, then high-resolution "focus" steps, with early
  exit when confident. Dynamic Resolution Network (NeurIPS 2021,
  https://arxiv.org/abs/2106.02898v3): a small predictor in front of the classifier picks the
  input resolution per image (about 34% less compute at similar ImageNet accuracy). Known from
  search summaries only, not read in full.
- **VLMs:** VisionThink and AwaRes (sections 4 and 5) both start from a low-resolution view
  with the *same* model and decide whether to fetch more; AwaRes reuses the first pass through
  the KV cache. CARES (section 2) decides up front with a separate proxy model.
- **Stated as an open problem:** Matryoshka Multimodal Models (arXiv 2405.17430, ICLR 2025)
  report a large gap between an oracle over token scales and any fixed scale, and name a
  "visual token predictor" as a promising next direction (from a search summary; verify the
  wording in the paper before quoting).
- **What is left that is specific to us** (a combination, not a new idea): (1) the model stays
  frozen and only a tiny head trains, where VisionThink/AwaRes fine-tune the LLM; (2) the
  decision is made from the vision features and the question *before* any LLM pass, where
  VisionThink/AwaRes need a full LLM pass to decide; (3) no helper model, where CARES needs a
  350M proxy; (4) a model trained at native budgets, so the cheap look is in-distribution;
  (5) an image-only vs question-aware comparison and end-to-end latency on an edge-size model.
- **Consequence:** the project's novelty has to be claimed for the research questions and
  findings on this model class (which is what the course criteria ask for), not for the
  mechanism.

## 9. Region-level selection for a frozen VLM (search only, 2026-11-12; nothing read in full)

Query: a small question-aware selector that picks which regions to encode at high resolution,
from low-resolution features, before the LLM runs, trained from the VLM's own attention, with
the VLM frozen. No paper matching all of these was found. Adjacent work to read before
claiming anything: HiDe (arXiv 2510.00054, attention-based zoom-in), QGSA (ACL ALVR 2026,
https://aclanthology.org/2026.alvr-main.24/, question-guided patch selection), QA-ViT (CVPR
2024, question injected into the vision encoder), ReVA (arXiv 2608.28707, Grounding DINO boxes
+ LoRA), MaS-VQA (arXiv 2602.15915), ViCrop / "MLLMs know where to look" (training-free crops
from the model's attention; from memory, not verified), AwaRes and ERGO (fine-tuned policies),
"Token-Efficient VLM ... Dynamic Region Proposal" (ICCV 2025, not read). A search that finds
nothing is not proof that nothing exists.

## 10. ViCrop: "MLLMs Know Where to Look" (arXiv 2502.17422v1, ICLR 2025)
Read 2026-11-12 from the PDF the user supplied (main paper in full; appendix headings only).
Code: https://github.com/saccharomycetes/mllms_know (not inspected).

- **Findings:** accuracy drops with the size of the answer region (TextVQA small / medium /
  large boxes: LLaVA-1.5 39.4 / 47.7 / 50.7); giving the model a crop around the ground-truth
  box in addition to the image fixes much of it (LLaVA-1.5 small boxes 39.4 → 70.0), shown as a
  causal intervention. The attention inside the LLM is concentrated on the answer's box in most
  layers, "even when they provide the wrong answer": the limit is perception, not localization.
- **Method (training-free):** an importance map from the model's own internals, a sliding-window
  box, a crop from the original image resized to the model's input size, and its tokens
  *concatenated* to the original image tokens. Three maps: `rel-att` (attention of the starting
  answer token to image tokens, divided by the same attention under the generic instruction
  "Write a general description of the image." to remove question-independent "register"
  attention; one target layer chosen on a small held-out TextVQA set, LLaVA-1.5 layer 14 of
  32; averaging all layers works about as well), `grad-att`, `pure-grad`.
- **Scale and compute:** LLaVA-1.5 and InstructBLIP (Vicuna-7B), fixed 336 / 224 px inputs;
  TextVQA, V*, POPE, DocVQA, AOKVQA, GQA, VQAv2; an RTX A6000. No training. Within our reach.
- **Results (LLaVA-1.5, no cropping → rel-att):** TextVQA 47.8 → 55.2, V* 42.4 → 62.3, POPE
  85.3 → 87.3, DocVQA 16.0 → 19.6; general sets unchanged or slightly up (AOKVQA 59.0 → 60.7,
  GQA 60.5 → 61.0, VQAv2 75.6 → 76.5). Overhead 1–2 s on the GPU per question; it adds tokens.
- **Limitations and future work (their words):** "the proposed ViCrop can only focus on one
  region in the image. We leave extending ViCrop to focus on multiple regions simultaneously for
  future work"; "Another limitation of the proposed methods is their time overhead and the
  addition of visual tokens"; "Matryoshka Query Transformer (MQT) ... enables MLLMs to have
  varying visual context size during inference ... which can further reduce our computational
  cost through rescaling the cropped image. We leave these inference cost optimizations to
  future works."; questions about relations and counting are not helped.
- **What this means for us:** the mechanism of G2 (the model's own attention picks the region,
  layer chosen on a held-out set, no training) is ViCrop's and must be credited to it. What
  remains ours is the efficiency direction they list as future work: start from the cheapest
  native budget of a model trained at several budgets, read the attention at the last question
  token in the same pass (no extra passes; ViCrop needs the answer token plus a second prompt),
  encode only the attended rows (position-indexed ViT) and append them, so cost goes *down*
  relative to full resolution instead of up; several rows rather than one box; an edge-size
  model; document benchmarks where their base models score 16–20. Their Table 2 is evidence
  that attention-guided detail does not hurt general benchmarks and helps V*, TextVQA and POPE.

## 11. HiDe: "Rethinking the Zoom-In Method in High Resolution MLLMs via Hierarchical Decoupling" (arXiv 2510.00054v3, ICML 2026)
Read 2026-11-13 from the PDF the user supplied (`notes/related_works/2510.00054v3.pdf`, 19 pages, main paper and appendix in full; figures not read).

- **Analysis (on V\*):** "zoom-in" = crop + upscale. Upscaling the whole image alone gives no stable gain and can hurt multi-object questions; cropping gives the gain because it removes background ("the dominant failure mode is background interference rather than object size"). Masking non-ground-truth regions raises accuracy monotonically; trimming redundant background tokens raises it too.
- **Method (training-free), two parts.** *TAD:* attention maps of the individual **semantic question tokens** (nouns, attributes), not of the first answer token, at one middle layer (Qwen2.5-VL-7B and Qwen3-VL-8B: layer 15; InternVL3-8B: layer 17), Gaussian-smoothed, min-max normalised, minus a noise prior from a generic "search" prompt (against "visual sink" tokens). *LPD:* threshold the maps, take connected components as boxes (several regions), and paste the boxes into one compact image that keeps their relative positions. The model then gets the **original image plus the compact image**.
- **Engineering:** one FlashAttention pass, attention weights recomputed only for the n query tokens, tensors offloaded to CPU: peak memory 96 GB → 20 GB.
- **Scale:** Qwen2.5-VL 3B / 7B / 32B, Qwen3-VL 8B, InternVL3 8B; V\*, HRBench-4K/8K; appendix: POPE, MME-RealWorld, DocVQA, COD10K. One 96 GB accelerator. No training.
- **Results:** V\* Qwen2.5-VL-7B 79.1 → 92.1 (ViCrop 82.2, RL-trained DeepEyes 90.1); HRBench-4K 71.8 → 77.5; HRBench-8K 67.9 → 75.4. Multi-box recall of the ground-truth region 0.914 vs 0.657 for ViCrop's single box. **DocVQA at full resolution: 81.7 → 81.8** (no gain). POPE +1.1.
- **Cost:** it adds tokens and time. V\* inference time: base about 7 min, HiDe about 14 min, ViCrop about 28 min, DeepEyes about 40 min. No token-ratio accounting, no comparison at equal cost.
- **Low-resolution experiment (appendix F, visual tokens capped at 512):** V\* 59.7 → 73.3, HRBench-4K 57.9 → 65.9, DocVQA 75.8 → 79.6 (ViCrop 78.2). Presented as a robustness check, not as a way to save cost; the capped setting with HiDe stays below the uncapped baseline (V\* 79.1, DocVQA 81.7).
- **Compact image alone (appendix G):** V\* 90.1 vs 92.1 with the original image: "global context remains important".
- **Layer choice:** stable within about ±1 layer; a few samples suffice to pick it (their Table 10).
- **Not in the paper:** cost below the baseline, measured latency against lower-resolution settings, a decision on when to apply it, any trained component, encoding only the selected patches (the compact image goes through the full pipeline again), small or edge models, native token budgets, document benchmarks beyond one DocVQA row.
- **What this means for us.**
  1. *Already published by HiDe:* several regions chosen from the LLM's own attention; reading attention at the question's content words rather than at the answer position; subtracting a question-independent noise prior; and, incidentally, "a low-resolution view plus an attention crop recovers part of the gap". Training-free attention selection now has ViCrop (ICLR 2025) and HiDe (ICML 2026); we cannot claim it.
  2. *Likely reason for our V\* failure on Qwen (F11):* we read the attention of the last prompt token at layer 23 of 28; HiDe reads the content-word tokens at layer 15 and reaches 92.1 on the same model. Our read-out, not the idea, was the weak part on photos.
  3. *Corroboration of F9:* in G1, sharp rows at the right place plus the blurry page (0.857) beat the whole page sharp (0.824) on the same questions. That is HiDe's background-interference effect, on documents and on Gemma.
  4. *To borrow, with credit:* per-question-token attention maps as selector features. On Gemma they are free in the first pass up to layer 23 (the layers below the shared ones run on every position), and layer 23 of 42 is at the same relative depth as their layer 15 of 28. Several non-adjacent rows in page order is our layout-preserving analogue of LPD.
  5. *Still ours:* cost below the stock budgets with measured time; sparse encoding of only the selected rows; the shared-keys shortcut; a trained head on the frozen model that decides whether and where to sharpen; an edge-size model with native budgets; documents as the main test.

## 12. QGSA: "Efficient Visual Grounding in VQA via Question-Guided Sparse Attention" (P. Yadla, independent researcher)
Read 2026-11-13 from the PDF the user supplied (`notes/related_works/42_Efficient_Visual_Grounding_.pdf`, 12 pages; main text in full, references skipped). **Venue not verified:** the PDF carries no venue line; an earlier search listed it as an ACL 2026 workshop paper (ALVR, https://aclanthology.org/2026.alvr-main.24/). A workshop paper at most, not a main-conference or journal paper. Check before citing a venue.

- **Method (trained, base VLM frozen):** a small module between the vision encoder and the language model. A scorer MLP on `[q; v_i; q ⊙ v_i]` (q = mean-pooled question embedding, v_i = patch feature) gives each patch a relevance score; hard top-k selection with Gumbel-Softmax and a straight-through estimator; a second MLP predicts the budget k per question (4 to 32). Losses, no box labels: answer log-probability with the selected patches against a random subset of the same size; alignment of selected patches with the question's nouns through a frozen CLIP text encoder; sparsity and several regularisers. About 1.2M trainable parameters; trained on VQA-RAD for 5 epochs, 1.5–2 hours on one GPU.
- **Scale:** SmolVLM-256M and SmolVLM-500M; VQA-RAD, A-OKVQA, RefCOCO.
- **Results as reported:** "exact accuracy parity" with the dense model while keeping about 17 of 576 patches. But the base accuracies are 3.5% (VQA-RAD), 1.0% (A-OKVQA) and 0.0% (RefCOCO): the model cannot do the tasks, so parity says nothing (the paper says so itself: "trivially tied", "at chance level"). Grounding IoU on RefCOCO 0.31% against 0.01% for random patches ("neither system achieves an IoU that would be practically useful").
- **Cost as reported:** the headline "91–99% fewer cross-attention FLOPs, up to 76× theoretical speedup" is a count for one stage. Measured end-to-end latency gets worse: 192 ms → 255 ms on the full evaluation set (their Section 4.6), 191.7 → about 294 ms on the ablation subset. Selection happens after the full vision encoder, so the encoder is never saved.
- **Adaptive budget:** collapsed to k ≈ 17 for every question type ("a genuine failure of the adaptive mechanism"); the author suggests direct supervision of difficulty instead of indirect regularisers.
- **Limitations (their words):** "SmolVLM-256M is too small to stress-test question-conditioned sparse attention"; a train–inference mismatch from a bypass projection.
- **Our reading:** the idea is stated (a small trained, question-conditioned, hard patch selector with a per-question budget on a frozen VLM), but there is no working evidence for it: no accuracy to preserve, near-zero localisation, slower in wall-clock time. Its scorer is the same signal we found to be at chance on Gemma (question embeddings against vision features, F9), which fits its 0.31% IoU.
- **What this means for us:** we cannot write "first trained question-conditioned selector on a frozen VLM"; cite it as an attempt. Our differences are the ones it lacks: selection before the encoder (so the encoder's cost is saved), the selector reads the LLM's own attention instead of raw embeddings, a model that can do the task, an accuracy gain at measured time, and direct supervision for the "sharpen or not" decision (the action tables of `scripts/30`), which is exactly what its author says was missing.

## 13. Follow-ups to ViCrop and coarse-to-fine selection, 2025–2026 (literature check of 2026-11-13)
**Status of everything in this section: NOT verified.** A sub-agent read each paper through a fetch tool that summarises (QGSA and HiDe excepted: sections 11 and 12 were read from the PDFs). Every number and every "frozen / not frozen" statement below must be checked against the PDF before it is cited. Venues are from search snippets.

Column key: (a) low-resolution first look with total cost below full resolution; (b) several regions; (c) confidence or learned "when" gate; (d) small trained selector on a frozen VLM; (e) the LLM's own attention as the selector.

| Paper | VLM status | (a) | (b) | (c) | (d) | (e) | Latency measured |
|---|---|---|---|---|---|---|---|
| LookZoom, arXiv 2610.32664 (Oct 2026) | LoRA + trained look token + head | partly | no | yes, learned | no (LoRA) | yes (trained look token) | yes, s/sample |
| GapSight, arXiv 2608.21762 (Aug 2026) | frozen | low-res yes; below full-res not shown | no | yes, learned | yes | no (hidden states) | no |
| Q-Zoom, arXiv 2604.06912 (Apr 2026) | frozen in stage 1, LLM tuned after | yes | no | yes, learned | partly (branches are LLM blocks) | distilled from attention | yes, throughput |
| SD-RPN, arXiv 2509.16944 | frozen + trained branch | low-res yes, adds crop | optional | no | partly | distilled from attention | yes, relative |
| Edge-to-Server, arXiv 2512.16349 | training-free | yes | no | yes, min-entropy | no | yes (ViCrop) | bytes sent, not compute |
| LookWise, arXiv 2603.00171 | training-free | no | partly | yes, token probability | no | yes | dataset totals |
| HiDe, arXiv 2510.00054 (section 11) | training-free | no | yes | no | no | yes | dataset totals |
| CropVLM, arXiv 2511.19820 | target frozen, external 256M cropper | not shown | no | no | external | no | ms per box |
| ERGO, arXiv 2509.21991; AdaptVision, arXiv 2512.03794 | RL fine-tuned | yes | no | AdaptVision yes | no | no | yes |
| QGSA (section 12) | frozen | no | patch-level | intended, collapsed | yes | no | yes, slower |

The three closest, as reported by the sub-agent:
- **GapSight** ("Learning to Look Again: Loss-Gap Supervision for Free-form Crop Routing in VLMs"): the VLM sees a low-resolution preview; a lightweight router on its hidden states outputs a gate (answer as is or look again), a utility estimate and one box; labels come from offline probing, the drop in answer loss when a candidate crop is added; "The VLM backbone is kept fixed; only the router and its auxiliary heads are trained." LLaVA-1.5-7B, InternVL2.5-8B, Qwen2-VL-2B on TextVQA, DocVQA, ChartQA, InfoVQA, V\*, MME-RealWorld-Lite (1,000-item subsets, 3 seeds). Crops on 0.515 of DocVQA, 0.350 of ChartQA, 0.765 of InfoVQA questions. No latency, no full-resolution baseline, one region. **This is the closest prior art to our planned trained head, including the labelling scheme of `scripts/30`.**
- **Q-Zoom** ("Query-Aware Adaptive Perception for Efficient MLLMs"): coarse pass, a gate and a region branch (three transformer blocks each, copied from the LLM) on the frozen backbone's hidden states, region branch trained on pseudo-labels from the model's own middle-layer attention, crop re-encoded and inserted, prefix KV-cache reuse. DocVQA, InfoVQA, ChartQA, OCRBench and high-resolution sets on Qwen2.5-VL-3B/7B, Qwen3-VL-4B, LLaVA-1.5. Speedups of 2.5–4.4× are against a 4,096-token baseline; at the same token setting its throughput is reported as 0.64–0.86× of the baseline.
- **LookZoom** ("The Answer Knows Where to Look: Zooming before MLLMs Answer under Visual-Token Budgets"): one prefill on the low-resolution view plus a trained look token whose attention is the pointer; a small head picks one of 8 views including "none"; Qwen3-VL 2B/4B/8B at 98/196/392 tokens per view on DocVQA, InfoVQA, ChartQA, TextVQA; the reader is LoRA-tuned. Reported findings that bear on us: (1) untrained pre-answer attention is a weak pointer at low budgets; (2) **two views of 196 tokens do not beat one view of 392** (72.6 / 76.0 / 81.0 against 74.9 / 79.3 / 82.2); (3) the learned gate zooms on almost every question; (4) latency 0.35 s against 0.25 s for the single view.

Consequences for the project (our reading, 2026-11-13):
- **Not ours:** low-resolution first look then selective detail (AwaRes, VisionThink, ERGO, AdaptVision, Q-Zoom); a trained "whether and where" head on a frozen VLM with loss-gap labels (GapSight); the LLM's attention as pointer on document sets at small budgets (LookZoom, SD-RPN, Q-Zoom); uncertainty-gated cropping without training (LookWise, Edge-to-Server); several regions (HiDe); KV-cache reuse across the two passes (AwaRes, Q-Zoom).
- **Not found in any of them:** (1) a comparison against the model's own lower-resolution settings at equal *measured time* that the method wins. Q-Zoom is slower than its baseline at equal tokens, LookZoom loses to the single larger view at equal tokens, GapSight reports no latency. (2) Any Gemma model or a model with a native budget ladder; the shared-keys prefill shortcut. (3) Encoding only the selected patches at high resolution into the same token stream (all re-encode a crop as a second image). (4) Full-width row bands for documents. (5) Several regions together with a gate and a cost below the baseline.
- **Position that survives:** the question "does selective high resolution beat the model's own resolution ladder at equal measured time?" is open and partly answered in the negative by these papers. Our contribution is to answer it on a model trained at native budgets, with the stock settings given the same runtime shortcuts, and to show which first-look signal (hidden state as GapSight, last-token attention as ViCrop/LookZoom, question-word attention as HiDe) makes the best trained head. The head design itself must be credited to GapSight / Q-Zoom / LookZoom.
- **To do before any claim:** read GapSight, Q-Zoom and LookZoom in full from the PDFs.

## 14. GapSight: "Learning to Look Again: Loss-Gap Supervision for Free-form Crop Routing in VLMs" (arXiv 2608.21762v2, 29 Aug 2026)
Read 2026-11-13 in full from the PDF the user supplied (text extracted; a sub-agent read all 925 lines and checked the tables' row sums). No venue printed; no code link. This replaces the unverified GapSight lines of section 13.

- **Method:** the target VLM "first receives a low-resolution global preview"; a "lightweight" router "consumes hidden states computed from the global preview" and predicts "a gate logit for preserve versus review, a scalar utility estimate, and a continuous crop box" (a choice from a candidate bank plus a bounded residual). "Inference is one-shot": answer immediately, or render one crop and answer from preview + crop. "The VLM backbone is kept fixed; only the router and its auxiliary heads are trained."
- **Labels (their first contribution):** for each training question a bank of candidate crops; utility of a crop = "the reduction in answer negative log-likelihood" when it is added; the best crop is the "where" target, a clearly positive gain makes a "review" row, low or negative gains make "preserve" rows, ambiguous rows are dropped (36% of their VQA rows). Labels are mined per backbone on official training splits (58,311 VQA rows from TextVQA, DocVQA, ChartQA, InfoVQA; 80,000 multiple-choice rows from GQA). **This is the labelling scheme of our `scripts/30`, published.**
- **Not stated in the paper:** the router's architecture, parameter count, which layer or positions it reads, the number of candidates, thresholds, loss weights, training schedule, compute.
- **Scale:** LLaVA-1.5-7B, InternVL2.5-8B, Qwen2-VL-2B; TextVQA, DocVQA, ChartQA, InfoVQA (1,000-question subsets), V\* (191), MME-RealWorld-Lite (1,919); 3 seeds.
- **Results (their Table 1, six-benchmark average, visual tokens):** InternVL2.5-8B base 52.25 at 256 tokens → GapSight 64.29 at 391 (ViCrop 55.84 at 512, CropVLM 57.16 at 512); Qwen2-VL-2B 44.65 at 144 → 56.02 at 332; LLaVA-1.5-7B 32.76 at 576 → 42.57 at 913. DocVQA on InternVL: 55.84 → 78.11. The bases are token-starved previews.
- **Gate (InternVL, their Table 5):** reviews 74% of TextVQA, 52% of DocVQA, 35% of ChartQA, 77% of InfoVQA, 54% of V\*, 26% of MME-Lite questions. A crop costs as many tokens as the preview.
- **Control that matters (their Table 3):** a router trained on *random* labels, at the same token count, already gains +5.85 on the four-VQA average over the base (64.00 vs 58.15); loss-gap labels reach 71.57. On InfoVQA random labels match loss-gap labels (53.5 vs 53.27). So part of the gain is simply a second view.
- **Efficiency:** visual-token counts only. No latency, throughput or FLOPs; no router overhead; **no comparison with the same VLM at a higher native resolution or at an equal token or time budget.** GapSight always uses more tokens than its base (1.5–2.3×).
- **Other gaps:** one crop only; no attention features and no ablation of the router's inputs; no oracle headroom; no gate accuracy; no "always crop" row for its own router; labels transfer poorly between backbones (0.44 of the utility retained), which they use to argue for per-backbone mining. No limitations section. Their Table 4 is inconsistent with 1,000-question subsets (the percentages imply about 200).
- **What this means for us:** the frozen-model-plus-router idea and the loss-gap labelling are GapSight's and must be credited. Open and ours to show: time, and the comparison against the model's own budgets at equal time (their base is a starved preview, never the model's better settings); what the head should read (attention vs hidden state); several regions; the ceilings (best band, sharpen only when it helps); a model with native budgets. Their random-label control is a control we should copy: a head trained on shuffled labels at the same sharpening rate.

## 15. Q-Zoom: "Query-Aware Adaptive Perception for Efficient MLLMs" (arXiv 2604.06912v1, 8 Apr 2026, preprint; extends SD-RPN, ICLR 2026)
Read 2026-11-13 in full from the PDF the user supplied (a sub-agent read all 1,697 lines; quotes are the paper's). This replaces the unverified Q-Zoom lines of section 13 **and corrects one of our conclusions there** (see the last bullet).

- **Method:** a coarse first pass under a token cap, run only through LLM layers 1..B ("a single prefilling pass", B = 18 for Qwen2.5-VL-7B, 24 for the 3B and Qwen3-VL-4B). A **gate** = 3 LLM blocks copied from layers B+1..B+3 and tuned, plus a linear head on the last question token; below a threshold "the MLLM seamlessly resumes its standard forward pass". A **region branch** (SD-RPN) = another 3 copied blocks whose last attention projections give a query–key heat map over the image tokens; smoothing, threshold, one enclosing box. The crop is "re-encoded" and its tokens "inserted just before the textual query", with "prefix KV-cache reuse" for the system prompt and coarse image up to layer B. One region.
- **Labels, no human annotation.** Gate: run the base model over a rising resolution trajectory, keep questions that fail low and succeed high, label a random resolution "need refine" if the answer there is wrong. Region branch: the base model's own response-to-image attention at a middle layer, with sink tokens removed and an ignore band between foreground and background.
- **Frozen or not:** stage 1 freezes the base model and trains only the branches (each branch is three full LLM blocks; parameter counts not stated). The headline Qwen rows add "Post-SFT": the whole LLM is fine-tuned on about 7K hard samples. Frozen-backbone rows exist without the gate: Qwen2.5-VL-7B document average 81.8 → 85.5 (SFT adds 0.6), high-resolution average 52.5 → 66.7. A one-block branch loses 2.7 points to the three-block one (their Table VI).
- **Data:** 185K samples for the region branch, 40–60K for the gate, train splits of the evaluated datasets (DocVQA, ChartQA, TextVQA, InfoVQA via Visual CoT); no image-level de-duplication stated. 10K pseudo-labels already give most of the gain (their Table VII). Compute not stated.
- **Scale:** LLaVA-1.5-7B/13B, Qwen2.5-VL-3B/7B, Qwen3-VL-4B; DocVQA val, ChartQA test, OCRBench, InfoVQA val, TextVQA val, V\*, MME-RealWorld-Lite, HR-Bench 4K/8K; lmms-eval; "a single NVIDIA RTX A6000". Seeds, repeats, intervals: not stated.
- **Results at a 576-token cap (their Table II):** Qwen2.5-VL-7B DocVQA 92.0 → 94.3, InfoVQA 70.1 → 79.4, ChartQA 83.0 → 85.6, average 81.8 → 85.6 at 0.81× the baseline's throughput; Qwen2.5-VL-3B average 76.9 → 82.0 at 0.73×; Qwen3-VL-4B 81.1 → 84.3 at 0.82×.
- **Efficiency.** Every throughput column is relative to the same model at the same cap, and Q-Zoom is always slower there (0.54–0.86×). The gate raises throughput from 0.63× to 0.81× on documents (Qwen2.5-VL-7B) at 85.6 vs 86.1. **Against the model's own higher caps** (their Fig. 8, Qwen2.5-VL-7B only, caps 256–4,096): "a dominant Pareto frontier"; with a 1,024 cap it passes the baseline's 4,096-token peak (85.9 on documents) with "a 2.52× speedup and a 53.0% token reduction", and with a 576 cap it beats the high-resolution peak (64.2) "by 2.5% while delivering a massive 4.39× acceleration". Stock reference (their Table I): 512 tokens 4.6 samples/s, 2,048 tokens 2.2 samples/s. Not stated: batch size, warm-up, runs, what the timing includes; no per-request latency, no time to first token, no table at matched time, no gate firing rates.
- **Training-free comparison (their Table V):** raw response-to-image attention as the selector reaches 84.2 on documents against 85.5 for the trained branch (most of the gap on InfoVQA: 76.5 vs 79.6) and 56.1 against 66.7 on high-resolution sets, at 0.34× throughput because it needs a decoding pass. Question-token attention taken at prefill (HiDe's signal, ours) is not tested.
- **What this means for us.**
  1. Published here: coarse first pass, learned "whether" gate, learned "where" selector reading the question token's intermediate features against the image tokens, crop inserted before the question with prefix cache reuse, labels generated by the model itself, document benchmarks. Our two-pass design is this design.
  2. **Correction to section 13:** it is not true that nobody compares against the model's own resolution settings. Q-Zoom claims a better accuracy–speed frontier than stock Qwen2.5-VL-7B across caps 256–4,096 (one model, one figure, two numeric points, headline with a fine-tuned LLM, batch size not stated).
  3. Still open after Q-Zoom: a strictly frozen model with a small head (theirs: two branches of three LLM blocks, plus an LLM fine-tune in the headline); a training-free selector from prefill attention; the low-budget range (70–560 tokens) on a model with native budgets; a matched-time table with intervals, batch-1 and batched regimes, per-request latency; several regions; models under 3B; train/eval image de-duplication.

## 16. LookZoom: "The Answer Knows Where to Look: Zooming before MLLMs Answer under Visual-Token Budgets" (arXiv 2610.32664v1, 23 Oct 2026, preprint)
Read 2026-11-13 in full from the PDF the user supplied (a sub-agent read all 1,850 lines, main text and supplement; tables extracted cleanly). This replaces the unverified LookZoom lines of section 13 and corrects two of them.

- **Method:** a low-resolution view of at most B visual tokens (98 / 196 / 392; 784 in the supplement); "a single prefill on [v, q, <look>]" where `<look>` is a trained token whose attention to the image (layers 13–16 for 2B, 17–20 for 4B and 8B, head average, smoothed) is the pointer; "a small MLP head" picks one of eight views including "none"; then "one answering pass on [v, T_a(I), q]". The second view is one region of the full-resolution image "re-encoded within the same per-view budget", as a whole second image placed before the question. "Two passes and no generation before the answer."
- **Not frozen:** the reader gets a rank-16 LoRA trained with GRPO; the look token has its own LoRA (acting only at its position), distilled from the model's answer-time attention on correct rollouts (no boxes). The head is trained on the outcomes of all eight views on 6,000 images × 3 budgets (144,000 passes per model). Training: 1.7–3.2 h on RTX 4090s.
- **Scale:** Qwen3-VL 2B / 4B / 8B; DocVQA val, InfoVQA val, ChartQA test, TextVQA val, a Visual-CoT document split; 500-question subsets, one seed, no intervals (full sets only for 4B at 196 tokens: DocVQA 70.7 → 81.7, InfoVQA 45.8 → 60.3).
- **Results (five-benchmark average, single view → LookZoom):** 2B 40.8 → 60.1 / 60.5 → 72.6 / 74.9 → 79.3 at 98 / 196 / 392 tokens per view; 4B 45.6 → 63.6 / 65.4 → 76.0 / 79.3 → 81.6; 8B 48.2 → 67.4 / 70.5 → 81.0 / 82.2 → 85.1. At 784 tokens it is level with the single view.
- **Latency (their Table 2, 4B, 196 tokens, batch 1, one RTX 4090):** single view 0.25 s; LookZoom 0.35 s; GapSight (their re-implementation) 0.33 s; ViCrop 0.38 s. No timing of a single view at a larger budget.
- **Corrections to section 13.**
  1. "Two views of N tokens lose to one view of 2N" is **not a statement of the paper**; it follows from reading across its budget columns (LookZoom at N against the single view at 2N): the average loses in 9 of 9 pairs (by 0.4–3.3), DocVQA in 9 of 9 (by 3.2–8.1), InfoVQA is split (4 wins, 1 tie, 4 losses). Their second view is one region as a full B-token image on a LoRA-tuned Qwen3-VL; ours adds about 117 tokens of selected rows at fixed 2× detail to a frozen Gemma and beats Stock-280 at equal tokens on the full sets (F10). Different things, but the DocVQA direction is against us and a reviewer will cite it.
  2. "Untrained pre-answer attention is a weak pointer" is **overstated**. By evidence mass it is diffuse (0.095–0.107 in the middle layers, 0.158–0.174 at the best top layers, look token 0.201–0.229; uniform 0.040). But for windows of fixed size it does as well as the trained token: at 98 tokens a randomly placed window gains +3.5 over the single view, "against +16.8 / +17.3 when placed by the pre-answer attention / `<look>` token"; "Windows of fixed size only need to contain the evidence, and both pointers place them equally well." The trained token helps only when the window size follows the pointer's spread (+9.9 / +3.2 / +1.5 at 98 / 196 / 392).
- **Other facts that bear on us:** a window centred on the ground-truth box reaches 69.3 against 61.3 for attention at 98 tokens (84.0 vs 80.7 at 196), so the "where" headroom is modest. The learned view head is worth +0.5 over the best fixed view (4B) and the 2B and 8B heads "zoom on almost every question". Zooming costs 1.3–3.6 points when the information gap is small and brings 10–15 when it is large. Their GapSight re-implementation has a gate AUROC of 0.85–0.89. Limitations in their words: the look token "is trained for each model, whereas a training-free pointer can be read from the raw attention once its layers are calibrated"; gains "concentrate where the information gap is large"; "zooming into several regions at once" is future work.
- **What this means for us:** (1) independent support for the training-free selector: calibrated last-prompt-token attention places a fixed-size region as well as a trained pointer, which is our F10 design. (2) A warning for the trained head: in their data the "whether / which view" decision adds little and tends to always zoom; the ceilings from our action tables decide whether a head is worth training. (3) Not done there: frozen model, several regions, encoding only the selected rows, equal-time or equal-token comparison against the model's own budgets, full sets, more than one seed.

## 17. Literature scout of 2026-11-13: what else exists (2026, mostly June–November)
A sub-agent searched the arXiv API and pulled arXiv HTML full text with curl (quotes are exact strings). Read level per paper: FULL-T = full text fetched, key sections and keyword hits read, not every line; ABS = abstract only. **None of these has been read line by line by us; read Vision-RL2, Foveated Compression and C²-Routing in full before citing details.** Text dumps: scratchpad `papers/<arxiv-id>.txt` (not in the repo).

**Closest to us**
- **Vision-RL2**, "Region-Level Policy Optimization for Fine-grained MLLM Perception" (arXiv 2609.19745, 17 Sep 2026; SD-RPN / Q-Zoom authors; FULL-T). Coarse view → lightweight RoI predictor (trained by RL, the MLLM frozen as scorer: "updating only the predictor without region annotations") → re-encodes only the foreground of the crop: "retaining only the visual tokens inside the foreground while background tokens never enter the vision encoder or the language model"; "The source-image tokens are not re-encoded in the second stage, and their KV cache from the proposal pass is reused in part of the LLM layers." Motivation: "localization tolerates roughly 3 – 4× stronger token compression than recognition". Qwen3.5 4B/9B, Qwen2.5-VL-7B and an appendix on the encoder-free Gemma-4-12B (token tiers as the budget knob). V\*, ZoomBench, HR-Bench, MME-RealWorld; a document suite in the pruning comparison. Wall-clock on one RTX A6000: "both models at the 576 limit surpass the base model at the 4,096 limit at 2.3× lower latency" (batch size not found). Limitation: "Our design deliberately keeps the reader frozen, so it cannot repair recognition failures that finetuning the full model can".
- **Foveated Compression** (arXiv 2610.07729, 6 Oct 2026; FULL-T). Frozen Qwen2.5-VL-7B; the full-resolution image is encoded once, 3×3 blocks are compressed by a trained merger (32.8M parameters), and one of nine cells is restored to native tokens in the same sequence. "Only the merger is trained; the vision encoder, native visual merger, and language model remain frozen." Result: "the learned selector significantly outperforms random and fixed allocation, but remains below strong whole-image resizing"; oracle 82.73 against 69.61 for the learned selector; all nine cells score the same on 78.5% of examples. No timing ("we do not claim an end-to-end efficiency advantage"). Future work: "exploiting spatial fidelity allocation will require selection signals that draw on language-model computation, together with stronger compressed representations."
- **C²-Routing** (arXiv 2611.14469, 10 Nov 2026; FULL-T). Black-box router (frozen SmolVLM-500M features as CARES, plus Grounding DINO-tiny) chooses crop or whole-image compression, with a fallback gate; frozen Qwen2.5-VL-7B/3B, InternVL3-8B; 18 datasets. Lowering the token cap alone "saves 55.64% FLOPs and 54.32% visual tokens, with a 0.63-point mean score loss." Latency protocol worth copying: one RTX 3090, batch 1, bf16, six warm-ups, three repeats, "including preprocessing and the frontend": 0.765 / 0.618 / 0.659 s for the capped baseline / CARES / theirs, i.e. CARES is faster. "A more reliable fallback criterion is needed".
- **Foveated Reasoning / FoveateR** (arXiv 2604.21079, ECCV 2026; FULL-T): low-resolution view, foveation "only when needed", high-resolution evidence injected "back into the same decoding trajectory" through a shared KV cache; Qwen2.5-VL 3B/7B fine-tuned with RL; DocVQA, InfographicsVQA among 12 sets.
- **TCRR**, "Resolution as a First-Class Decision" (arXiv 2609.34942; FULL-T): a small router (about 18 ms) predicts a global downscale factor per query for unmodified Qwen3-VL / InternVL3.5; prefill latency including the router; limitation: "it currently operates uniformly across the entire image".
- **PACE** (arXiv 2608.27206, Findings of EMNLP 2026; FULL-T): training-free downsampling plus pruning; future work: "Uncertainty-triggered or query-conditioned recovery of high-resolution crops is a promising extension."
- **Bifocal** (arXiv 2610.18399; FULL-T): training-free pruning that keeps fine query-focused patches and average-pooled coarse tokens for the rest in one sequence (after the full encoder). **VisionWeave** (arXiv 2610.07987; FULL-T): coarse and fine tokens in one sequence chosen per block, LLM fine-tuned, 30K A100 hours.

**On Gemma 4**
- **Gemma 4 Technical Report** (arXiv 2607.02770; FULL-T): "we share the KV cache with ratios of 20/35 and 18/42 for the E2B and E4B model"; token budgets 70–1120; E4B InfographicVQA 70.0 at 1120 tokens against 54.8 at 280 (thinking mode). No prefill latency per budget.
- **"How Much Can We Prune?"** (arXiv 2610.23974; FULL-T): post-vision token selection on frozen Qwen3-VL-4B and Gemma 4 E4B; "This is a retained-token-budget comparison, not a wall-clock-matched study." Its appendix describes what pruning inside Gemma 4 must keep consistent (per-layer inputs, masks, shared KV state).
- **"A Table Is Worth 64 Tokens"** (arXiv 2608.26949; FULL-T): training-free two passes (find the relevant tables in heavily downscaled images, then reason at native resolution) on Gemma 4 E4B and others, multi-table financial QA; token counts only: "Measuring wall-clock latency, memory use, and FLOPs would be necessary to establish the full computational trade-off."
- **Edge NPU measurement study** (arXiv 2610.40039; FULL-T): Gemma4-E2B run at a fixed 256 tokens; budgets not swept. **OPTIC** (arXiv 2610.31309): compresses E4B's per-layer embeddings (memory only).

**Latency methodology**
- **"Rescuing Your Pruning"** (arXiv 2610.33688; FULL-T): "the vision encoder, not the LLM, dominates prefill time in native-resolution MLLMs … keeping 40% of tokens at the encoder runs faster than keeping 10% at the projector."
- **"Beyond Accuracy: Auditing Spatial Provenance …"** (arXiv 2608.00077; FULL-T): "Shortened prefixes accelerate batched prefill, but TTFT gains are smaller and detector latency can erase them; reports must identify the model, task, batch size, position policy, detector source, and measured path."
- **PAA-Bench** (arXiv 2610.24740; FULL-T): pruning methods timed end to end at batch 1; no lower-input-resolution baseline found. **"Seeing is Free, Speaking is Not"** (arXiv 2607.09520, ACM MM 2026): "each output token costs 11 to 39× more wall-clock time than each input token".
- **RidgeFill** (arXiv 2611.09709; ABS): retrofits late-layer cache fill for 1.25–1.6× faster time to first token on Qwen models; the nearest thing to using KV sharing to speed prefill.

**Open problems these papers state and, as far as the scout found, nobody has done**
1. Selection of where to keep detail that draws on the language model's own computation, in one mixed sequence (Foveated Compression's stated future work; its pre-LLM selector loses to resizing). *Our F10 is a direct data point here: selection from the LM's attention beats the model's own resized setting at equal tokens.*
2. Mixed resolution that also saves encoder time over the whole image, timed against downscaling (Foveated Compression and Bifocal run the full-resolution encoder; Vision-RL2 skips background only inside the crop).
3. Query-conditioned or uncertainty-triggered recovery of detail after cheap compression (PACE, TCRR, LoRe name it).
4. A reliable fallback gate (C²-Routing).
5. Wall-clock for two-pass document methods (the table paper), and latency reported by regime with "lower the input resolution" as a timed baseline (the provenance audit asks for batch size to be reported; pruning benchmarks time only batch 1).
6. Gemma 4 E2B/E4B specifically: nobody times the five native budgets, uses the 18/42 KV sharing to shorten image prefill, or does query-aware zoom on E4B.
7. Whether "localisation needs less resolution than recognition" holds beyond one backbone and benchmark (Vision-RL2 calls its probe "a diagnostic on one backbone and one benchmark rather than a general law").

## 18. UG: "Training-free Uncertainty Guidance for Complex Visual Tasks with MLLMs" (arXiv 2510.00705v3, 26 Jun 2026; Kim, Xiao, Alaniz, Xian, Akata; code at github.com/ExplainableML/ug-framework)
Read 2026-11-13 from the arXiv HTML at the user's prompt: abstract, method (section 3), the visual-search experiments (4.1), the efficiency section (4.5) and the limitations; the video sections and the appendices were NOT read. Before this, section 13 had only its abstract.

- **Idea:** "a model's uncertainty decreases when provided with relevant visual information." Candidate visual inputs are scored by the model's own output uncertainty: "Average Entropy" of the generated tokens (or, for yes/no tasks, the yes-minus-no probability of the first token); "the input with the lowest uncertainty is used for a final inference".
- **UG-Search (images):** sliding-window crops (crop size one-sixth of the image for visual-search sets, one-half for standard QA, stride half the crop); "Each crop is scored by feeding it, along with the original image, to the MLLM"; "the final answer is then generated based on this selected crop only. To improve efficiency in practice, we cache the original image's key-value (KV) states and reuse them across all scoring passes." No training.
- **Results (their Table 1):** Qwen2.5-VL-7B V\* 64.9 → 81.7, HR-Bench 4K 60.1 → 74.9, 8K 53.1 → 66.3, TextVQA 76.1 → 79.7, DocVQA 93.1 → 94.2; InternVL2.5-8B V\* 71.7 → 91.1; LLaVA-OV-7B V\* 74.4 → 86.9. Above ViCrop (69.6 / 63.3 / 51.9) and the fine-tuned Thyme on the same Qwen model.
- **Cost:** very high; throughput on V\* falls from 1.961 to 0.060 examples per second for InternVL2.5-8B scoring itself (about 33× slower). Their fixes: a smaller scoring model (a 4B scorer reaches 89.0 at 0.078 examples/s), external pre-filters (YOLO, SAM2), parallel scoring. "The primary limitation of our framework is the increased inference cost introduced by the scoring stage, which requires multiple forward passes." They name "a lightweight distilled scorer or a cascaded scoring scheme" as a direction.
- **What this means for us.** (1) It is the exhaustive, training-free version of "where": try every candidate and keep the one the model is most sure about. Our action tables try every band too, but store only the gold-answer scores, not each band's answer entropy, so this selector cannot be read off the current tables; adding per-band entropy to `scripts/30` would cost one more table run. (2) It gives a label-free way to train our head: teach the one-shot head to predict the lowest-entropy band (their "lightweight distilled scorer" direction), instead of GapSight-style labels that need gold answers. That would make the selector trainable on unlabeled pages and questions. (3) As an efficiency method it is the opposite of ours (many passes at full resolution); as an accuracy reference on DocVQA it gains only +0.9.

## 19. A list of 15 "2026 top-venue" papers suggested by another assistant, verified and read (2026-11-13)
A sub-agent first checked that each item exists, then read the real ones from arXiv HTML (quotes verbatim; figures not viewed). One item was NOT FOUND ("VerDA"); several titles or venues in the list were wrong. Read levels vary and are stated. Texts: scratchpad `papers/`.

**Changes to our picture**
- **"Attention Sinks in VLMs Are Borrowed, Not Seen" (arXiv 2610.15855, Oct 2026 preprint; read in full).** Ten models including **Gemma-4-E4B and E2B**. A training-free, entropy-triggered re-look: question-to-image attention picks a window (one-third of the grid side), the crop is inserted into the reasoning. For Gemma 4: "its selector instead uses two full-attention layers ... and skips the edit"; their Table 13 lists "Gemma-4-E4B 17, 23" (chosen on 60 V\* images that are part of the evaluation set). "Most Gemma-4 layers instead use a sliding window ... In its full-attention layers, which do reach the text-sink, no image token takes a large share." "Gemma-4-E2B and Gemma-4-E4B share keys and values across their last 20 and 18 layers (from layers 15 and 24)". E4B results at 1,120 tokens with thinking: V\* 55.0 +11.0, HR-Bench 4K 68.1 +1.9, 8K 62.4 +5.0. No document benchmarks; no latency ("Every question costs one extra prefill"); the trigger fires on ≥ 99% of E4B questions. Masking high-attention outliers does not help on Gemma 4. **So a training-free attention crop on Gemma 4 E4B is published**; it is the nearest prior work on our model and must be cited. It differs from ours: photo benchmarks, full-resolution first pass, thinking mode, question-token read-out at layers 17 / 23, no cost reduction.
- **ERGO (arXiv 2509.21991; abstract and sections 2–5.2 read).** RL-fine-tuned Qwen2.5-VL-7B outputs a box from a downsampled image and answers from the full-resolution crop; baselines are the same model under pixel caps, latency with vLLM on an H100 at batch 16: "ERGO surpasses Qwen2.5-VL-7B on the V\* benchmark by 4.7 points while using only 23% of the vision tokens, achieving a 3× inference speedup." No DocVQA / InfoVQA. Removes any "first to judge against the model's own resolution settings" claim (with Q-Zoom and Vision-RL2).
- **LearnPruner, "Rethinking Attention-Based Token Pruning ..." (arXiv 2604.23950, ICLR 2026 per the arXiv comment; main text read).** A 0.53M trained module on frozen LLaVA / Qwen2.5-VL for token pruning. Two statements that bear on our head: "text attention and last token attention consistently outperform the other criteria across almost all layers"; and a null result: "we attempt to insert an additional LPM module in the LLM as well, combining token features and attention distributions to predict importance scores. However, the results show no further performance improvement, indicating that attention signals are already sufficiently reliable and token features cannot provide complementary information."
- **Entropy-Gradient Grounding (arXiv 2604.08456; main text read).** Training-free but needs a backward pass; reports documents: Qwen2.5-VL DocVQA 90.81 → 91.16, InfoVQA 69.02 → 73.43; InternVL-3.5 58.73 → 79.54 and 41.22 → 53.73; one region can hurt DocVQA (61.25) where two regions help (65.07); 2–10× the base latency.
- **AGAR (arXiv 2606.12898; main sections read).** Rendered-text pages, not documents; late-layer pooling of last-query-token attention is best; "Localization quality is largely decoupled from answer correctness"; argues the bottleneck is use of the evidence, not finding it.
- **"Learning to Zoom Efficiently with a Contrastive Curriculum" (arXiv 2609.03206, EMNLP 2026 per the arXiv comment).** RL-trained zoom tool; includes Gemma 4 E4B at 1,120 tokens in an appendix ("The performance of all variants tested is not great"); "recall is most indicative for final performance ... failing to cover the area of interest is more harmful than zooming in onto a region that is too big"; excludes InfographicVQA because zooming did not help there in their setup.
- **Localization heads:** Kang et al. (arXiv 2503.06287, CVPR 2025; read) fix 3 heads chosen by attention sum and spatial entropy; Sengar et al., "Few Contrastive Attention Heads ..." (TMLR 2026, presented at NeurIPS; abstract, slides and poster only) use two contrastive prompts and the top-10 heads. Both on referring-expression benchmarks, no documents.
- No bearing on us: RAR (ICLR 2026; abstract and poster only), DeepScan (external experts), AIF, PlaM, DLMR, KAWHI, Thyme, GazeEarth.

**Tested at once on our stored features (`scripts/35_free_selectors.py`, by lookup in the validation tables; DocVQA / InfoVQA ANLS; our selector 0.812 / 0.488, best band 0.906 / 0.665):** late-layer pooling 0.814 / 0.485; row smoothing 0.813 / 0.490; position-prior correction 0.812 / 0.487; the top 1 / 3 / 5 / 10 heads ranked on the training table 0.809 / 0.487, 0.809 / 0.489, 0.812 / 0.485, 0.814 / 0.485; **the published E4B read-out (question tokens, layers 17 and 23) 0.787 / 0.446, i.e. worse than ours by 0.025 / 0.042**; its maximum over tokens 0.771 / 0.433; the product of both 0.809 / 0.481; single layers 23 / 35 / 41: 0.806 / 0.477, 0.812 / 0.484, 0.807 / 0.475. The 32 stored heads are nearly interchangeable (training-table scores 0.60–0.64). **None of the published tricks moves the training-free selector; everything derived from the first look's attention sits at the same level.**

## 20. Search of 2026-11-16 (a): is same-model self-distillation across token / resolution budgets published? (Sonnet agent; pages opened unless marked)

**Verdict: partly. The broad idea is taken; do NOT claim "self-distillation across token budgets" as new.** Not yet re-read by the main assistant; the 2026 items are unreviewed preprints.

- **FCoT-VL (arXiv 2502.18512, full text read by the agent): the closest.** Teacher = the same frozen InternVL2 with all tokens; student = tokens halved or quartered by a stride-2 1-D conv; ViT and LLM frozen, only the projector and the compression module train; KL to the teacher plus cross-entropy on labels; about 2M mostly OCR pairs; after a post-training stage 103–104% of baseline at 50% of the tokens.
- **EPIC / progressive consistency distillation (arXiv 2510.00515, NeurIPS 2025; read):** same weights as teacher with up to 30% more tokens; 0.3 CE + 0.7 KL during LLaVA-1.5 instruction tuning.
- **RP-OPSD (arXiv 2607.24447; read):** resolution is the axis (student sees 1/4 of the pixels, EMA teacher the original), label-free, but the WHOLE model is fine-tuned; gain reported at the original resolution.
- **LT-OPD (arXiv 2609.32353; read)** and **SCOPD (2609.34044; abstract only):** full-token copy teaches a pruned-token student, label-free; full fine-tuning (LT-OPD).
- **EM-KD (2511.21106, AAAI 2026; abstract only)**, **SigLIP-HD (2607.09488; abstract only; a vision encoder mimics its own high-resolution features)**, **M3 (2405.17430; read; no distillation, whole model trained)**. Snippet only: LLaVA-KD, MoVE-KD, VoCo-LLaMA, the cross-resolution distillation line in plain vision (2109.06875, 2112.09532).
- **What still distinguishes F19 (the main assistant's reading):** nothing in the model is trained, not even the projector; the token count is unchanged (the module improves each native budget instead of compressing); a zero-init residual of 1.4M parameters costing under 1 ms; teacher = the model's own next budgets through its stock processing; architectures compared at matched size; measured time. This is a narrow combination, not a new idea.

## 21. Search of 2026-11-16 (b): small trained modules on the visual tokens of a frozen VLM (Sonnet agent; abstract or HTML pages opened, numbers second-hand)

**Verdict: the modules are not novel; novelty is thin and lies only in the experimental combination. Frame as an empirical study, not a new architecture.**

- **Already done:** zero-init content-adaptive pooling equal to average pooling at step 0 (LLaVA-UHD v3, 2511.21150: avg pool 59.2 → CA 60.7 at 256 tokens; LLM trained in later stages); un-pooled / high-resolution features injected into pooled queries by local cross-attention (TokenPacker 2407.02392, Hiwin / LLaVA-UHD v2 2412.13871, Cambrian SVA 2406.16860); tiny enrichers (HIRE 2506.17608, about 0.25M, LoRA on the LLM); projector-only tuning with ViT and LLM frozen (VisionZip 2412.04467: 92.0% → 95.5% of vanilla at 160 tokens); a zero-init bottleneck residual adapter on frozen-VLM visual tokens, 0.3–6M parameters (unreviewed Hugging Face checkpoint `quin210/spatial-vlm-adapters`: +3 to +4 on VSR for Qwen / InternVL, about 0 on LLaVA-1.5, −2.0 on Idefics2).
- **Connector comparisons exist** (DeCo 2405.20985; "To Preserve or To Compress" 2410.06765; TokenPacker table 3; Honeybee 2312.06742): average pooling is a hard baseline; conv connectors about equal to it; global learned queries (Q-Former / resampler) worst on fine detail; local, pooling-anchored, content-aware modules best. Our "local CNN beats global attention" agrees with this line, so it is a confirmation.
- **Not found:** a matched-size comparison of post-pool residual modules with ViT, projector and LLM all frozen; anything trained on Gemma 3 / Gemma 4 pooling; a comparison of this kind with measured time against the same model's stock budgets.
- **Expected effect size from this literature: +1 to +3 points** over tuned pooling at matched tokens. Baselines reviewers will expect: TokenPacker, LLaVA-UHD v3 CA pooling, HIRE, VisionZip's tuned projector.

## 22. Search of 2026-11-16 (c): "token count is not latency" and controls for zoom methods (Sonnet agent; mostly abstract pages, numbers to be re-checked before citing)

**A. Tokens vs time: partly established.**
- Established: FLOPs / token count are poor proxies for in-LLM pruning ("Token Pruning in MLLMs: Are We Solving the Right Problem?" 2502.11501; DART 2502.11494: 9× fewer tokens ≈ 2× end to end; cause given: FlashAttention incompatibility); random pruning and plain downsampling are strong baselines (UniPruneBench 2511.02650; VTC-Bench 2510.07143, ACL 2026); the vision encoder dominates time to first token for small LLMs (FastVLM 2412.13303, table 10); on edge devices removing ALL visual tokens saves at most about 10% of energy for 1–4B models ("Seeing is Free, Speaking is Not" 2607.09520).
- Not found: a per-stage decomposition (preprocessing, ViT, prefill) of time to first token against the stock budget ladder of one small model, the crossover budget below which fewer tokens cannot help, batch 1 against batches, or anything on Gemma-class models. F18 fills part of this; a batch and second-GPU sweep would complete it.

**B. Controls for zoom methods: the placebo control appears to be open.**
- No paper found that uses N placebo / random crops with an oracle chooser to measure how much "best crop" headroom is selection luck (our F16). Nearest: ViCrop's oracle crop without a random arm (2502.17422); FOVEA appendix F.1 (2605.01345): oracle / distractor / random crop 52% / 10% / 12%, n = 50, used to validate a probe.
- Partly established: the model's own attention beats external localisers (ViCrop); always-crop can hurt and a confidence gate helps (AdaFocus 2603.00171). Trained selectors (CropVLM 2511.19820, VLM frozen, RL) were not seen compared against attention at matched compute; our F15 / F17 do that.
- Multi-look methods and whether the LLM is trained: ZoomEye (training-free tree search), V*/SEAL, DeepEyes (RL), Chain-of-Focus (SFT + RL), Pixel Reasoner (RL), CogCoM (trained), GeoEyes (reports tool calls collapsing into task-agnostic patterns). Most report no measured time.

## 23. Search of 2026-11-16 (d): question-guided foveation INSIDE the vision encoder (Sonnet agent; abstract / HTML pages, numbers second-hand; one more targeted search needed before any novelty claim)

Idea checked (proposed 2026-11-16 after F18 / F19): patchify at high resolution, run all patches through the first few ViT layers, a small selector reading those shallow features plus the question keeps some regions sharp, the rest are MERGED to a coarse grid, the remaining ViT layers run on the mixed set, the LLM sees mixed-resolution tokens in one pass; ViT and LLM frozen; selector supervised by the same model at full resolution.

**Verdict: partly; the full combination was not found.** The unusual part (selection at an intermediate ViT depth on shallow high-resolution features, so the full-resolution ViT cost is NOT paid) was not found anywhere.

- **Closest: Foveated Compression (arXiv 2610.07729; Qwen2.5-VL-7B frozen).** One pass, mixed resolution by merging (1 of 9 cells kept native), selector supervised by the full-resolution model's behaviour. Differences: selection AFTER the ViT (full ViT cost paid, no time or FLOPs reported); selector 10.8M + merger 32.8M trained; question cross-attention gave no gain (69.80 vs 69.77); labels from 9 offline LM runs per example. **Warnings for us: learned selector 69.61 vs oracle 82.73 vs native 78.85, and a plain downsample to the same token share scores higher (70.99).** Selector quality is the open problem.
- **QG-VTC (2504.00654):** question-guided merging inside CLIP ViT layers 12–22 at 336 px; LLM LoRA trained; no high-resolution input. **QA-ViT (2402.05472):** question-aware ViT layers, token count unchanged. **IPCV (2512.18747):** training-free pruning inside the ViT from layer 3, question-blind, 70.9% of vanilla GPU time. **LLaVA-UHD v3 (2511.21150):** pooling inside the ViT, question-blind, retrained.
- Other mixed-resolution work: mmVB Visual Budgeter (2610.18858; per-image resolution level from a thumbnail, 1.6M trained, frozen MLLM); AwaRes (2603.16932; two passes, LoRA + GRPO); Quadformer (2304.00287) and APT (2510.18091), question-blind at the pixel input; FoveateR (2604.21079), FOVEA (2605.01345), CropVLM (2511.19820). Snippet only: FAVE (2609.04392), Foveation-Guided Dynamic Token Selection (2607.09480), "When Text Matters" (2609.34861; argues that injecting text too early limits selection).

## 24. Search of 2026-11-16 (e): second, stricter check of in-encoder question-guided foveation (Sonnet agent; 14 papers opened as arXiv HTML, some truncated; confidence stated by the agent: medium)

**Verdict: no single paper found with the full combination; novelty would be the combination only. Cite QG-VTC, Foveated Compression, IPCV and PS3 / VILA-HD as nearest neighbours.**

- **QG-VTC (2504.00654), closest.** Question-conditioned (CLIP text CLS projected through the ViT's own W^Q), keep top-n and softly merge the rest INSIDE the ViT, remaining layers run on the reduced set, vision encoder frozen. Differences: only deep layers (even layers 12–22 of 24, so almost all ViT compute is still paid); 336 px, high resolution explicitly out of scope; no spatial coarse / fine grid; projector trained and LLM LoRA-tuned; FLOPs only, no measured time.
- **IPCV (2512.18747):** training-free pruning inside the ViT from layer 3, question-blind, pruned tokens reconstructed and restored before the LLM; measured end-to-end 71% of vanilla at 50% retention (Qwen2-VL-7B).
- **Foveated Compression (2610.07729):** mixed native / merged tokens, frozen backbone, self-supervised selector, but after the full ViT; states that it reports no time or FLOPs.
- **PS3 / VILA-HD (2503.19903; snippet only here, known from before):** low-resolution global encoding, then text-prompt-guided selection of high-resolution regions, of which only the selected ones are encoded. This IS selective high-resolution encoding with a saving in encoder cost; it needs a specially pre-trained encoder and selects from LOW-resolution features (our F16 says that information is missing on infographics). The most important neighbour for the claim "high-resolution cost is never fully paid".
- **Others, each missing a key part:** FAVE (2609.04392; external detectors choose crops, adds time: 74.5 vs 59.0 ms); Foveation-Guided Dynamic Token Selection (2607.09480; 224 px classification, no text); "When Text Matters" (2609.34861; pruning after the encoder and inside the LLM); LLaVA-UHD v3 / v4 (in-ViT merging, question-blind, ViT retrained); FALCON (registers, ViT trained); EvoPrune (2603.03681; in-encoder merging, training-free, question-blind); FlashVLM, Pyramid Token Pruning, mmVB, GapSight (outside the encoder); Q-Zoom (2604.06912; region proposal from LLM layer 18, crop re-encoded; under matched caps throughput often below 1.0×); MAViE (2607.24424; routing after ViT read-out, 384 px); VScan (2505.22654; snippet); Panther (2411.13909; instruction injected into early ViT layers, no token reduction); ELIP (2309.16738; text-guided in-ViT pruning for contrastive pre-training); FlexAttention (2407.20228).
- Not possible in this search: Semantic Scholar / OpenReview "cited by" lists.

## 25. Full-text readings of 2026-11-16 (PDFs supplied by the user in `notes/related_works/`; read by Sonnet agents from text extractions, figures lost; verbatim quotes with page numbers in `notes/related_work_quotes_qgvtc_ps3_foveated_ipcv.md`)

Idea under test: question-guided foveation at an early encoder layer (section 23). **Verdict after full-text reading: no paper has the whole combination, but each claim we would make has published prior art, and two papers report evidence AGAINST the core of the idea.**

- **QG-VTC (2504.00654).** Claims question-guided keep-and-merge inside the encoder "achieving lower computational costs" (p3). **It tested early layers and they were worst:** ablation A1 (compression at layers 1-3-5-7-9-11, question-guided, encoder FLOPs 36.87%) scores 54.83 / 47.89 / 80.22 (GQA / TextVQA / POPE) against 58.49 / 57.44 / 82.32 for layers 12–22; "Its suboptimal performance demonstrates that low-level visual features exhibit weak correlations with semantics" (p7). 336 px only; high resolution left to future work, "which may necessitate fine-tuning of all parameters within the vision encoder" (p9). Projector and LLM LoRA trained; TFLOPs only.
- **Foveated Compression (2610.07729).** Frozen Qwen2.5-VL-7B; zero-init residual merger on the 3×3 mean (32.77M), trained by KL to the frozen full-resolution model without labels (the same construction and loss as our refiner / merger line); mixed native + merged tokens in one pass. **Its selector without LLM computation is weak:** learned 69.61 vs oracle 82.73 vs native 78.85; probe AUC 0.52 for the prefill-free signal vs 0.77 for first-token decoder entropy; question content gives −0.03; plain 2× downsampling (72.43) beats it; conclusion: selection "will require selection signals that draw on language-model computation" (p9). No encoder saving, no time measurements (stated, p8).
- **PS3 / VILA-HD (2503.19903).** States our diagnosis: pruning methods "still need to process the whole image in the ViT, resulting in large ViT latency" (p25); measured ViT latency 0.286 s → 0.096 s at 25% of patches, 1512 px (table 6). Selection score from low-resolution features is "infeasible to locate fine-grained details", so it adds a high-resolution score from a 3-block ConvNeXt at 1512 px (p5), i.e. a cheap high-resolution reader already exists. Query = last-token LLM state (an extra LLM pass). Non-selected regions dropped; whole model trained; encoder pre-trained on 75M images; selector supervised by boxes.
- **IPCV (2512.18747).** Training-free, everything frozen, prunes at encoder layer 3, question-blind; measured time 70.9% / 60.8% / 51.7% of vanilla at 50 / 35 / 20% retention (Qwen2-VL-7B), but OCRBench falls 80.3 → 76.3 → 70.8 → 23.7. Names "absence of language guidance" as the open challenge.
- **LLaVA-UHD v3 (2511.21150).** Uniform 2×2 merging inside the encoder at layers 4, 18 (27): TTFT 233 → 82 ms at 1024 px; "earlier inserted layers yielding greater latency reduction" (p9); early insertion "disturbs the pre-trained feature modeling flow, thereby necessitating an extra pre-alignment stage" (p18); encoder, projector and LLM trained. Zero-init MLP equal to average pooling at step 0 (our CA arm). Table 4: avg pool 59.2, CA 60.7, pixel-unshuffle 57.5 at 256 tokens.
- **CropVLM (2511.19820).** External 256M cropper, RL on ground-truth answers, target frozen; beats ViCrop attention (Qwen2.5-VL avg 56.42 → 59.75 ViCrop → 67.14 CropVLM); higher-resolution croppers do better (p7); box generation alone 418–691 ms (table 6).
- **FAVE (2609.04392).** External detector + separate crop encoder; adds time (59.0 → 74.5 ms); "without token pruning or learned selection" (p3). Cites SD-RPN (region predictor distilled from the MLLM's attention) and Q-Zoom, not yet read.
- **Honeybee (2312.06742).** Table 9: C-Abstractor 70.6, D-Abstractor 69.7, linear 70.0, 2-layer MLP 70.2, resampler 64.2 (matched token count, not matched parameters; LLM trained).

**Consequence:** what is left for the idea is "a trained selector on shallow HIGH-resolution features of a frozen stock encoder, merge instead of drop, measured time". QG-VTC's A1 and Foveated Compression's probe both predict that such a selector is weak. The oracle gate and above all the learnability gate decide; prior odds are poor.

## 26. Recency sweep of 2026-11-16: June–November 2026 only (Sonnet agent; arXiv abstract pages only, no full texts)

**Verdict: no decisive match found on arXiv for "question-conditioned selector at an early ViT layer, frozen encoder, merge to coarse, measured vision time". Coverage: arXiv reasonably sampled (13 date-filtered queries); ICLR 2027 submissions on OpenReview, Hugging Face listings, venue lists and Google Scholar NOT covered.**

- **In-encoder pruning is now a busy 2026 line, almost all training-free and drop-only:** MSDG-Prune (2609.36916; "query-weighted" saliency inside the encoder, 7.8× prefill speedup, ViT time not given); SVD-Prune (2611.02284; encoder-side option, 4.18× end to end, apparently question-blind); BtsPruner (2611.04537; up to 5.95× latency on LLaVA-NeXT); SPIDER (2609.34977); **STD "Shallow to Deep" (2609.25635): abstract says pruning in shallow vision-encoder layers "consistently hurts performance"** (question-blind); DeSAP (2604.11240, April; prunes within the visual encoder by text-token similarity; to be read in full).
- **Measurement-side neighbours:** "When Do Fewer Visual Tokens Accelerate Inference?" (2608.03649; pilot on 30 examples, RTX 3090 and A100: fewer tokens do not guarantee lower latency); "Rescuing Your Pruning" (2610.33688; 36 configurations, LLM stage 3.49× but TTFT only 1.54×); PACE (2608.27206).
- **Mixed resolution / foveation:** SpiralFovea (2607.00780; input tokenizer, entropy-driven, question-blind); "Hierarchical and Query-Aware Visual Token Pruning for High-Resolution LVLMs" (2610.24102; training-free, 2.0× throughput); LoopLook (2610.30824; revisits a mid-to-late encoder window, adds time); QART (2610.22957); MAViE's listing says its numbers are placeholders.
- **To read in full (PDFs wanted):** DeSAP 2604.11240, MSDG-Prune 2609.36916, STD 2609.25635, 2608.03649, 2610.33688, 2610.24102, Q-Zoom 2604.06912, SD-RPN.

## 27. Full-text readings of 2026-11-16 (b): two measurement papers and Q-Zoom (Sonnet agent, text extractions, figures lost; PDFs in `notes/related_works/`)

**Verdict: our measurement thesis ("tokens are not time; the encoder carries the cost") is now largely PUBLISHED, by "Rescuing Your Pruning" (October 2026). Q-Zoom / SD-RPN already do attention-distilled region selectors. Neither does in-encoder question-guided foveation.**

- **"Rescuing Your Pruning" (arXiv 2610.33688; Qwen2.5-VL-7B, A100, batch 1, 5,000 TextVQA samples, TTFT with one generated token).** "the vision encoder, not the LLM, dominates prefill time in native-resolution MLLMs, so where tokens are removed matters more than how many: keeping 40% of tokens at the encoder runs faster than keeping 10% at the projector" (p1). Dense TTFT 213.06 ms = encoder 120.43 + projector 0.65 + LLM 85.10 (p9). Projector pruning to 10%: LLM stage 3.38× but TTFT 1.38×; best (encoder 70% + projector 10%) 1.54× (table 3). LLM time fitted as 15.9 ms + 0.067 ms per token, R² 0.99: "Once the LLM approaches its floor, token count is no longer a reliable proxy for latency" (App. C.2). Encoder pruning there = ToMe / SAINT, question-blind, training-free rules; OCR retention at 10% keep 24.9 training-free, 56.4 after post-training with EVERY module unfrozen (282K samples). Not covered: preprocessing share, a model's native budget ladder, small models, zoom, frozen recovery.
- **"When Do Fewer Visual Tokens Accelerate Multimodal Inference?" (arXiv 2608.03649; Qwen2.5-VL-3B, RTX 3090 and A100, batch 1, 120 examples).** "Fewer visual tokens do not guarantee lower end-to-end latency"; a pre-vision resolution rule saves more on A100 (8.92 ms) than a post-vision pruner removing eight times more tokens (4.02 ms); autoregressive probe gates never break even (+71 and +204 ms). Effects are small and concentrated in 6 of 120 examples; LLM prefill and decode not separated; its "decision location" taxonomy (pre-vision / post-vision / autoregressive) has no in-encoder location.
- **Q-Zoom (arXiv 2604.06912) and its predecessor SD-RPN ("Catching the details: Self-distilled RoI predictors for fine-grained MLLM perception", Shi, Pei, Dong, Xu, ICLR 2026).** Region selector = 3 LLM-style blocks reading LLM layer-B hidden states (B = 18 of 28 for Qwen2.5-VL-7B) of a coarse first look; trained by self-distillation from the model's own response-to-image attention at a middle layer (sink tokens removed, tri-state pseudo-labels; 10K pseudo-labels already give most of the gain; equal to 68K ground-truth boxes); base model frozen for this stage, LLM fine-tuned on 7K samples in the full system. A gate trained on correctness across a resolution ladder skips the zoom. The RoI is cropped and re-encoded (second encoder pass). **At a matched token cap Q-Zoom is slower than the plain baseline: 0.81× (Qwen2.5-VL-7B), 0.73× (3B), 0.82× (Qwen3-VL-4B); 0.50× without the gate (table II).** Its headline 2.52× / 4.39× is against a 4,096-token baseline. DocVQA 92.0 → 94.3, InfoVQA 70.1 → 79.4 at 576 tokens.

**Consequences.** (i) Do not present "the encoder dominates / LLM time is near a floor" as our finding; cite 2610.33688 and report ours as a confirmation on a small model with the native budget ladder and the preprocessing share. (ii) Label-free selector supervision from the model's own attention is SD-RPN's. (iii) Still not found: the placebo control for zoom headroom (F16); a timed two-pass zoom against the model's next larger budget (F18; Q-Zoom's own table II agrees in direction); question-guided foveation inside the encoder with everything frozen.

## 28. Full-text readings of 2026-11-16 (c): four recent pruning papers (Sonnet agent, text extractions, figures lost; PDFs in `notes/related_works/`)

**Verdict: none does in-encoder question-guided foveation. All four are training-free and DROP tokens. Early in-encoder reduction (STD) and question conditioning (DeSAP, MSDG-Prune, Hierarchical) appear in separate papers, never together. None evaluates DocVQA, InfoVQA, ChartQA or OCRBench (TextVQA only), and none isolates vision-encoder time.**

- **STD, "Shallow to Deep" (arXiv 2609.25635).** The only one pruning inside the ViT from shallow layers; question-blind; drop only. "pruning in shallow layers consistently degrades performance … shallow layers primarily function as edge detectors with chaotic attention maps" (p1). Table 1 (LLaVA-1.5-7B, average retention): full multi-layer pruning 95.4 / 93.3 / 90.5% against 96.1 / 94.1 / 91.0% without shallow pruning at 192 / 128 / 64 tokens, i.e. a cost of 0.5–0.8 points. The failure is of [CLS]-ATTENTION as a shallow signal; a deterministic shallow high-frequency cue works better. Prefill 323 → 83 ms on LLaVA-NeXT-7B at 160 tokens (4090D, POPE). Lists document understanding as future work (p10).
- **MSDG-Prune (arXiv 2609.36916).** Full encoder runs; tokens dropped afterwards; saliency = hidden-state update magnitude over a depth window, weighted by cosine between projected tokens and query embeddings. Window ablation (tables 16–17): shallow windows (0→5, 2→7) lose only about 0.3–1.4 points of relative accuracy against the best mid-late window; the last layers are worst. "Query relevance alone performs below random selection" (table 6: 86.7% vs random 90.0%).
- **DeSAP (arXiv 2604.11240, MM '26).** Calls itself encoder-side, but scores on the last and second-last layer, so the full encoder runs; question-conditioned by cosine with text embeddings; fold-in merge to kept tokens. TextVQA on Qwen2.5-VL-7B: 84.8 → 63.2 at 88.9% pruning. Prefill 52 → 22 ms on LLaVA-1.5-7B (H20).
- **Hierarchical and Query-Aware … (arXiv 2610.24102).** After the encoder; cosine between projected tokens and the LLM's input embeddings of the query; LLaVA-NeXT-7B only; the query score changes TextVQA by about 0.1 points (table IV).

**Consequences for the gates.** (i) Evidence on shallow features is mixed, not uniformly negative: raw shallow attention is a poor signal (STD, QG-VTC A1), but shallow update magnitudes carry almost as much saliency as mid-late ones (MSDG-Prune). No one has tested a TRAINED question-conditioned selector on shallow features. (ii) A plain cosine between the question and visual tokens is a weak selector by itself (MSDG table 6, Hierarchical table IV, Foveated Compression's ablation), so the learnability gate's head must do more than that. (iii) Nobody reports document benchmarks or encoder-stage time for these methods; both would be new in our evaluation.

## 29. Limitations and future work stated by the papers (read 2026-11-17)

Two Sonnet reader agents read text extractions (pypdf, figures lost, some tables garbled) of 21 papers and returned every passage where the authors state limitations, failure cases, future work, open problems or untested assumptions, with verbatim quotes and page numbers. Reader A (11 papers): "I did not read all 11 files line by line. For each file I grepped the whole text for limitation, future-work, "did not", "remain", "fail", "degrad" and similar terms. I then read in full the abstract, intro, method, results, ablation, conclusion, limitations, appendix, failure-case and efficiency sections around the hits. Reference lists and benchmark-description appendices were skipped. Unread body text could hold a few missed sentences." Reader B (10 papers): read all 10 files in full in chunks (bibliographies skipped); quotes verbatim with pypdf line breaks joined into spaces. Page numbers are the PAGE markers of the extractions (Dyna-ViT's PDF numbers its pages from 2844; the extraction's PAGE n is used). After each quote, the reader's verdict on whether it can be tested with a frozen small VLM plus a ~1M-parameter module (or no training) on document / infographic QA: Y / N / P (partly). Items marked "reader's note" are the reader's judgement, not the authors'. The reports were copied from the session transcript on 2026-11-17; nine quotes were spot-checked against the extractions and match up to line-break artifacts (2610.07729 p8 and p9, 2502.17422 p10, 2504.00654 p8–9 and p9, 2610.32664 p17–18, 2608.03649 p1, 2609.25635 p10, QGSA p9, Q-Zoom p7).

### Reader A

**2312.06742v2, Honeybee: Locality-enhanced Projector for Multimodal LLM.** No limitations section; none found in the conclusion beyond the first item (reader checked the body, App. B, D, G).
- p8, Conclusion: "areas such as projector design and the approach in handling multi-faceted data with instructization processes remain underexplored or unclear." Motivation, not future work. P.
- p12, App. B.3: "While further architectural variations are explorable under the proposed design principles, we leave them for future investigation." Y.
- p12, App. B.1 (negative result): "we observe a slight performance drop when further increasing the number of MLP layers (i.e., 6-layer MLP)." Y.
- p15, App. D (fragment; the start is cut off by a page/column break, referent unreadable, appears to concern training recipes): "ing its application scope or rank, we did not explore these further in this study." N.
- p15, App. D: "continued LLM training can diminish its pre-trained knowledge and capabilities. Our experiments reveal that excessively long training is counterproductive, with around 10k training iterations being the most effective." N.
- p4 (also p2): "we observe the resampler suffers from tackling spatial understanding tasks compared to the linear projector." Y.
- p18, App. G.4: "the performance of 7B-scale Honeybee slightly falls short compared to LLaVA-1.5." (POPE). N.

**2502.17422v1, MLLMs Know Where to Look (ViCrop, ICLR 2025).** Section "Limitations and Future Work", p10.
- p10: "The proposed ViCrop methods do not enhance all types of questions equally. We have observed that questions concerning relations and counting are particularly difficult for ViCrop methods to help answer. This is expected as the proposed ViCrop can only focus on one region in the image. We leave extending ViCrop to focus on multiple regions simultaneously for future work." Y.
- p10: "Another limitation of the proposed methods is their time overhead and the addition of visual tokens. While the overhead is reasonable (a few seconds), we believe it can be significantly optimized as an inference-time mechanism, for example by utilizing lower precision, and weight quantization. Furthermore, Matryoshka Query Transformer (MQT) (Hu et al., 2024) enables MLLMs to have varying visual context size during inference. ... We leave these inference cost optimizations to future works." P.
- p10: "we have observed that the proposed methods tend to have some complementary benefits, and therefore exploring ways to combine them (for example based on the prediction uncertainty) is also a very interesting direction for future research." Y.
- p9 (authors' untested hypothesis for weaker gains on InstructBLIP): "InstructBLIP only trains its connector and not its backbone LLM during tuning... therefore the LLM cannot effectively use the additional (cropped) image tokens provided through visual cropping." Sentence before it, as extracted: "the LLM does not adapt to use the image tokens, rather the image tokens are adapted to optimally prompt the LLM". P.
- p9: the V* high-resolution two-stage strategy "declines the performance of grad-att and pure-grad for InstructBLIP." Y.
- p9: external tools (SAM, YOLO, CLIP) "are weaker than all the proposed internal ViCrop methods, thus we did not explore them further." Y.
- p9: "grad-att declines about 3.5 percentage points in accuracy" when averaging layers. Y.
- p16, App. E (authors' conjecture on SEAL beating rel-att on V*): "We think this might be because SEAL is designed and tuned specifically toward high-resolution images". N.
- p10, Table 4 (data): rel-att about 1.16 s vs 0.17 s per answer token on LLaVA-1.5.

**2503.19903v2, Scaling Vision Pre-Training to 4K (PS3 / VILA-HD).** §9.1 "Current Limitations", p26.
- p26: "In this work, we do not add any filtering on the richness of visual details in the images, which is necessary for future improvement." N.
- p26: "This heuristic can be improved, for example, by running OCR model to detect regions with texts for text-heavy downstream applications". Y.
- p26: "Currently we vanillaly generate high-res QA data from low-res data, which does not reflect the real distribution of high-res images in the wild." N.
- p26: "the current patch selection only select important regions and process all the scales in those regions, while it is usually the case that not all the scales need to be processed. Learning to select which scale to process is hard to be supervised because of lack of labeled data. All these issues can be addressed by using, for example, reinforcement learning instead of supervised learning". P.
- p26: "each group of high-res patches only have the context of the low-res patches but not high-res patches from other groups. This might affect PS3's ability to model long-range correlation of high-res details." P.
- p26 (did not work): Gaussian smoothing of the selection map "improves the performance when selecting all the patches... Nevertheless, this degrades the performance when selecting only parts of the patches, which is possibly because the selection score of salient objects is smoothed out if they are small." Y.
- p27, §9.2: "it is still an open question of how to combine vision-language and self-supervised pre-training"; also videos and DINOv2 at 4K. N.
- p22, §7.3: "DocVQA... needs more coverage of the image, which is probably because one usually needs to read the whole document to answer the questions." Y. And: "We also observe degraded performance on all benchmarks when selecting only tokens at 756 scale". Y.
- p12, §4.4: "scaling at test time still performs worse than training time, which is possibly because 1) the MLLM receives lower-quality supervision... and 2) the LLM is not adapted to longer context length during training." P.
- p17/18: PS3 "lower performance on OCRBench and TextVQA, leaving huge room for improvement in the future"; VILA-HD "slightly worse results than NVILA and Qwen2-VL on OCR-related benchmarks including ChartQA, DocVQA, TextVQA, InfoVQA, and OCRBench... adding such data in pre-training can potentially solve the problem." N. PS3 "worse than PECore on MME-RealWorld, which is possibly because the benchmark requires capabilities such as counting". N.
- p23, §7.4: "the performance on ChartQA and DocVQA does not change, which is probably because the current high-res SFT data does not contain document images." N.
- p10: "we cannot scale up to 4K resolution while selecting all the high-res patches due to the drastic computational cost". N.

**2504.00654v1, QG-VTC: Question-Guided Visual Token Compression.** "Limitations", p8–9.
- p8–9: "our approach compresses visual information using a predefined compression rate. However, in practical applications, we have observed that for certain tasks, less refined visual information may be sufficient or alternatively, additional visual information may be necessary to provide satisfactory answers. To address this shortcoming, our next step will be to investigate the use of dynamic compression rates for compressing visual information." Y.
- p9: "constrained by hardware and computational resources, we have not yet discussed the scenario involving high-resolution inputs, especially for document related VQA tasks, which may necessitate fine-tuning of all parameters within the vision encoder." P.
- p8, Conclusion: "We aspire to apply our methodology in the construction of a document-based intelligent question-answering system, which highly relies on high resolution visual information and will be the focus of our future research endeavors." P.
- p13, App. D: "It is undeniable that there still exist some visual information irrelevant to the answer, which can be regarded as high-frequency noise. We analyze that this is due to the fact that, after the model identifies the most relevant visual regions, the number of vision tokens falls below the prescribed compression rate, resulting in some extraneous visual information being included as fillers. This also underscores the necessity of exploring dynamic compression rates in our future endeavors." Y.
- p6 (data): "as the number decreases, the performance exhibits a downward trend"; at 36 tokens "its performance can only be maintained at above 91.3%." N. p8 ablation: single-layer compression A4/A5 worse than the hierarchical schedule; question guidance matters (A7 vs A9). N.

**2510.00054v3, HiDe: Rethinking Zoom-In via Hierarchical Decoupling.** Limitations / future work: none found (reader checked the abstract, intro, §3–6, Impact Statement and Appendices A–L; no limitations section, no future-work sentence). Nearest items:
- p3, §3.1 (claim): "even when the target object size matches the size achieved by zoom-in, the model still fails."
- p4, §3.1 (claim): "simply enlarging the object does not deliver stable gains; on multi-object tasks, magnification can even hurt performance. This indicates that zoom-in works primarily because cropping removes large amounts of irrelevant high-resolution background, not because the upscaling makes the model 'sees more clearly'." Y.
- p2: training-free methods "are often inefficient at inference due to multiple forward passes and exhibit high miss rates, especially when handling multiple objects." P.
- p17, App. G: "using only the cropped image yields slightly lower performance than combining it with the original image, confirming that global context remains important". Y.
- p17, App. I / p18 Fig. 12: "HiDe incorrectly localizes the target region, leading to an incorrect answer." Y.
- p9, Table 4: ViCrop on Qwen2.5-VL ">96 GB (OOM)" for full attention maps. P.
- Reader's flag: the upscaling claims are the authors' analysis on V* / HR-Bench, not document QA.

**2511.19820v2, CropVLM: Learning to Zoom for Fine-Grained VL Perception.**
- p8, §4.3: "CropVLM is slower in generating bounding boxes because it relies on text generation to produce coordinate values... The underlying model (i.e., SmolVLM 256M Instruct) has a highly restricted numeric output vocabulary... generating numbers between 0 and 100 requires emitting multiple tokens per number, which increases decoding time. ... Future work can perhaps explore alternative approaches to the design of the cropping network." Y.
- p10, App. A: "Our experiments rely exclusively on English-language models and datasets"; "we highlight the need for future research on fairness-oriented evaluation in cropping-based VLM pipelines". N.
- p11, App. C: "the gains are less consistent on V* and HR-Bench 4k/8k, suggesting that for models operating at very high resolutions, the benefits of external cropping may diminish in settings that are out-of-distribution for the cropping model." Y.
- p12, App. F (negative result, supervised tight-box training): "Results show that a cropping network of this size cannot effectively learn to produce useful bounding boxes for VQA, that tightly enclose the region of interest for each image–question pair. While the model can generate bounding boxes of a similar size, it consistently fails to position them in the correct locations during testing". Y.
- p12, App. F: "IoU does not correlate strongly with VQA accuracy and should not be used as a proxy metric for VQA performance."; "our reinforcement-learned CropVLM tends to predict substantially larger boxes, suggesting that when precise localization is difficult, the model compensates by expanding the region". Y.
- p12/13, App. D, Table 9: without the full image accuracy drops (SmolVLM 55.02 → 49.13 on TextVQA). Y.
- p14: "failure cases in which the image crop provided by CropVLM distracted the model". Y.

**2511.21150v1, LLaVA-UHD v3 (Progressive Visual Compression).** A.7.1 "Limitations" and A.7.2 "Future Work", p21.
- p21: "MLLM performance gains do not imply fully optimized ViT pretraining... Interestingly, we find that its relative performance does not improve significantly, and in some benchmarks even degrades... This suggests that the current MLLM training pipeline alone may be insufficient to fully optimize the ViT, leaving its visual representation learning far from saturated." N.
- p21: "Still faces quadratic complexity explosion... it does not fundamentally overcome the quadratic complexity of self-attention. When the input resolution grows exceedingly large (e.g., beyond 4K), the model still encounters substantial computational costs and long inference latency." N.
- p21, Future Work: "we will focus on MLLM-centric pretraining of vision encoders... progressively replacing quadratic-complexity operators with linear-complexity counterparts". N.
- p8, §4.4: "the sharp token reduction (1024 to 256) weakens fine-grained representation, leading to severe OCR&Chart degradation. In contrast, our content-adaptive pooling alleviates this issue... while incurring nearly no extra cost compared to average pooling. Utilizing a parameterized module like pixel-unshuffle as WTC causes notable performance degradation due to convergence challenges." Y.
- p14, A.3: "Pre-alignment is necessary. Since the RPE and WTC modules are directly integrated into the ViT architecture, they inherently alter the original encoding flow and disrupt the pre-trained feature distribution." Y as a caution (paper's claim, from fine-tuned encoders).
- p9: "when 3 WTC layers are introduced, the efficiency gain reaches saturation". N.

**2512.18747v1, IPCV: Information-Preserving Compression for MLLM Visual Encoders.** No explicit limitations section (reader checked the abstract, intro, §3–6 and appendix).
- p8, Conclusion: "Looking ahead, IPCV provides a flexible foundation. Future work may focus on refining the reconstruction mechanism and further analyze the Attention Stabilization component to improve semantic preservation and computational efficiency". Y.
- p7, §4.2: "ViT-stage pruning baselines are prone to removing visual tokens that are critical for grounding textual understanding, resulting in pronounced accuracy degradation. This issue is particularly evident on visual detail-sensitive tasks (OCRBench, VizWiz, TextVQA)"; "LLM-stage pruning methods... performance declines noticeably when aiming for higher speedups". Y.
- p5, Table 1 (data): at 20% tokens OCRBench 23.7 vs 80.3 vanilla (35%: 70.8; 50%: 76.3). Y.
- p8, Table 5 / §5.2: IPCV+V2Drop collapses (OCRBench 5.4, VQAtext 17.4); "V2Drop's performance can be less stable under different architectures". P.
- p8, §5.4: "later pruning is more accurate but less efficient, while earlier pruning is faster with a slight accuracy drop". Y.
- p7, §5.1: "ViT-stage methods such as IPCV retain more LLM tokens and consequently incur larger KV caches, yet this overhead remains acceptable". N.

**2609.04392v1, FAVE: Foveated Adaptive Visual Encoding.** No limitations section and no future-work sentence (reader checked the abstract, intro, §3–5, Conclusion, App. A–D and the qualitative section). Relevant statements:
- p3 (scope): "Spatial selection remains separate from local encoding"; p5: "Ground-truth boxes fix spatial selection, removing proposal quality as a confound". Y.
- p14, App. D.3: "OCRBench also contains document-, chart-, and other OCR-oriented categories that are not directly targeted by our TextVQA training setup." (OCRBench 54.5 → 55.8 overall vs +13.5 on scene text, p8 Table 6.) Y.
- p14, App. D.2: TextVQA evaluated with "OCR-conditioned LLaVA-style" prompting. N.
- p8, Table 5: TTFT 59.00 → 74.51 ms (+26%) with FAVE (K=16, M=1) on FastVLM-1.5B. P.
- p19: "The field example exposes a different failure mode: object–attribute binding." N.

**2610.07729v2, Foveated Compression: Selective High-Resolution Preservation.** §5 Limitations, p8 (reader: closest paper to our setup).
- p8 (full text): "The current selector remains below strong whole-image resizing, and matched probing indicates that compression-sensitive signals are only weakly accessible before language-model computation. Moreover, preserving one native-resolution cell cannot recover information lost across the remaining compressed regions. Our token ratios measure visual tokens entering the language model, not end-to-end compute: Foveated Compression runs the full-resolution vision encoder once, whereas pixel-space downsampling also reduces vision-encoder cost. The comparison with downsampling is therefore favorable to the baseline in wall-clock terms, and we do not claim an end-to-end efficiency advantage. We do not report wall-clock or FLOPs measurements, and we do not benchmark against attention-based pruning methods such as FastV [5] and SparseVLM [40] or crop-and-reprocess methods such as V* [34] and ZoomEye [26] under matched token and compute budgets. All spatial statistics, including the oracle gap, selector margins, and tie rates, are specific to the 3 × 3, K = 1 action space; how they change with finer grids or larger K remains untested. We evaluate a single frozen VLM backbone; broader backbones, finer action spaces, and adaptive budgets remain future work." Y for finer grids, larger K, the crop-and-reprocess comparison, wall-clock measurement and adaptive budgets.
- p8–9, Conclusion: "These results suggest that exploiting spatial fidelity allocation will require selection signals that draw on language-model computation, together with stronger compressed representations." Y.
- p7, §4.4: prefill-free selector AUC for predicting compression failure 0.5239 (95% CI [0.4796, 0.5700]) vs 0.7651 for first-token decoder entropy; "Compression-sensitive information is therefore weakly accessible before prefill but substantially more predictable after language-model computation." Y.
- p6, §4.2 / p7: K=1 oracle 82.73 macro vs 69.61 learned selector; "all nine cells receive the same task score on 78.5% of examples". Y.
- p7, §4.4: "Region prediction is not the only limitation. On OCRBench, Foveated Compression trails downsampling at both 11.11% tokens (49.30 vs. 57.30) and approximately 20% tokens (58.40 vs. 67.00)". Y.
- p8, §4.5 (negative result for a small trained selector): "Question content does not provide a measurable gain: removing it yields 69.80 versus 69.77 for the full selector". Y.
- p7, §4.3: matched-budget downsample (70.99) beats the learned selector (69.61): "strong whole-image resizing nevertheless remains better overall". Y.

**2608.21762v2, GapSight: Loss-Gap Supervision for Free-form Crop Routing.** Limitations / future work: none found (reader checked the abstract, intro, method, experiments, mechanism analysis and conclusion; no limitations section, no appendix text). Reader's caution: preprint, small evaluation subsets (1,000 per VQA set, 191 on V*), router parameter count not stated. Authors' caveats and findings:
- p6: "useful crops are only partially transferable across VLMs. Off-diagonal retention averages 0.44 across all benchmark-transfer pairs... sharp drops on ChartQA and MME-Lite. ... This supports mining loss-gap labels per backbone rather than training a universal crop selector." Y.
- p6, Table 3: loss-gap labels beat random and CLIP relevance by 7.57 and 4.69 points; "the useful crop is the region that improves the target answer, not merely a plausible or semantically related region". Y.
- p6, Table 4: "InfographicVQA shows both substantial rescues and higher harm than TextVQA, reflecting a task mixture where local text and global layout both matter." Net +80 corrections vs 27 regressions. Y.
- p1 (claim about prior work): "Training-free crop methods avoid annotation but pay for test-time search or rely on external signals that only indirectly reflect answer quality." P. Reader: the router reads LLM hidden states of the global view, so the global LLM pass is already paid; the text never says what the second prefill costs; cost claims unclear.
- p6: token-cost comparisons count visual tokens only; no wall-clock or latency numbers. N.

### Reader B

**2610.32664v1, LookZoom: "The Answer Knows Where to Look: Zooming before MLLMs Answer under Visual-Token Budgets".** Section "F. Limitations", p17–18.
- p17–18: "The <look> token is trained for each model, whereas a training-free pointer can be read from the raw attention once its layers are calibrated for that model; the token replaces this calibration by training on the model's own answers, without box annotations. Its gains concentrate where the information gap is large: at 392 tokens it is on par with the strongest baseline, and at 784 tokens all methods are close. We study text-rich images, where tight budgets make the evidence illegible; zooming into several regions at once and extending the token to video frames are left for future work." Y.
- p9, Conclusion: "Multi-step looking, multi-image inputs and video are natural next steps." P.
- p19, Sec. G: "The window can miss the evidence when the low-resolution view offers a plausible distractor, such as the heading instead of the factory name; a tight adaptive window can clip a word at its border; a correct window can still be read on the wrong line of a dense table; and on very tall infographics a window that contains the evidence is too large to be magnified." Y.
- p1 / p3: "the attention available before answering does so only in the top layers, at a depth that varies across models, and diffusely." (p3: pre-answer middle-layer evidence mass 0.107 / 0.097 / 0.095 for 2B / 4B / 8B vs 0.167 / 0.142 / 0.144 from answer tokens.) Y.
- p3, Obs. 2: "This sharpens pointing, raising the evidence mass of the 2B model to 0.217 / 0.247 at 196 / 392 tokens, but it costs reading: compared with the same RL fine-tuning without this loss, single-view accuracy drops in 8 of 11 benchmark–budget settings, by up to 2.7 points". N.
- p3, Obs. 3: "zooming costs 1.3–3.6 points when ρ < 1.6 and brings 10.3–15.1 points when ρ > 18." Y.
- p13: "for the adaptive window alone, the gain at 98 tokens (+9.4) turns into a loss at 392 tokens, where the tight window discards context that the single view still provides." Y.
- p6/12, p11–12 (result on a baseline, Qwen2.5-VL-7B): DeepEyes-7B "trails its base model by 9.8 / 15.2 / 15.9 points at 98 / 196 / 392 × 322 pixels per image". N.
- Reader's answers to the extra questions: the signal is the attention of a trained `<look>` token (rank-16 LoRA on the first ℓmax layers), read from layers 13–16 (2B) or 17–20 (4B, 8B), i.e. one extra prefill over the full prompt, no generation, no early exit claimed (p4–6). Latency: p7 Table 2, batch 1, one RTX 4090, against other zoom methods at the same per-view budget (single view 0.25 s, ViCrop 0.38 s, AttWarp 0.60 s, Ground-then-crop 1.26 s, GapSight† 0.33 s, Ours 0.35 s); no higher-resolution single pass timed, no vision-encoder split. Reader's note: the plain single view at 392 tokens scores higher than LookZoom at 196 (79.3 vs 76.0 for 4B, 82.2 vs 81.0 for 8B), with no latency given for it. Random-region control: yes, p7: "at 98 tokens a randomly placed window gains only +3.5 points over the single view, against +16.8 / +17.3 when placed by the pre-answer attention / <look> token"; p13: "Random windows barely help, pointed windows help substantially". Models: Qwen3-VL-2B, 4B, 8B.

**2604.06912, Q-Zoom: "Query-Aware Adaptive Perception for Efficient Multimodal Large Language Models".** No limitations or future-work section (reader checked the abstract, introduction, related work, method, experiments, ablations, conclusion and appendix). Body items:
- p8: "On LLaVA, gains are marginal because its low base resolution (336 × 336) forces the gating network to almost universally trigger the RoI branch for high-resolution test images, limiting throughput improvements." P.
- p8: "Notably, we exclude extreme-resolution samples for LLaVA-series models during SD-RPN training, as their limited base resolution causes instability in pseudo-label extraction." P.
- p7: "Even with rigorous positional alignment, pre-trained LLM backbones lack the inherent capacity to fuse these dual-stream (coarse global + dense local) inputs. The sudden influx of concentrated local features can distract the model, overshadowing the global context." Y.
- p4: "We apply a strict heuristic: response accuracy across resolutions should approximate a Heaviside step function... Unstable cases where the model succeeds at low resolutions but fails at higher ones—are discarded." Y.
- p15: "we observe that the attention distributions of Qwen-series models differ substantially between textual/document images and natural images. To address this, we introduce a distinct natural-image prompt". Y.
- p10–11: "Perceptual accuracy improves progressively, peaking at B = 18 before degrading."; "A single-layer projection yields suboptimal localization, showing the network requires sufficient depth to translate intermediate features into dense heatmaps." (Table VI: R=1 76.2 vs R=3 78.9.) Y.
- p10 / Table V p11: "The Attention strategy attempts to bypass training but suffers from noisy localization due to irrelevant background artifacts. Furthermore, it severely degrades throughput, as extracting the attention map requires a costly auto-regressive decoding pass before cropping." (Qwen2.5-VL-7B raw attention 0.34× baseline throughput on documents vs 0.59× for SD-RPN.) Y.
- p3 (description of prior work, not the authors' result): "deriving these attention signals intrinsically requires multiple redundant prefilling passes or computationally heavy auto-regressive decoding steps."
- p2 (own prior work): the preliminary SD-RPN "operated under a rigid pipeline without query-aware routing and suffered from spatial misalignment."
- Reader's answers to the extra questions: the signal comes from a separate trained branch (R=3 blocks initialised from LLM layers B+1…B+R, B = 18 for Qwen2.5-VL-7B, 24 for Qwen2.5-VL-3B / Qwen3-VL-4B, 15 for LLaVA-1.5) reading layer-B hidden states and the last query token; no full LLM pass, no decoding; refined samples pay a second, partial prefill (p2, p4–5, p15). Latency: relative throughput on one A6000 (LMMS-Eval), batch size not stated, encoder time not separated; at the same 576-token cap 0.64–0.86× the baseline; headline 2.52× / 4.39× against a 4,096-token baseline (p8, p10, Tables II–III). Random-region or placebo control: none found ("I searched the full text for "random" and "placebo""); the only controls are raw attention, GroundingDINO with 1 or 2 boxes (Table V) and a ground-truth-box SD-RPN (Table VII, 78.0 vs 78.1). Models: LLaVA-1.5-7B / 13B, Qwen2.5-VL-3B / 7B, Qwen3-VL-4B, ZwZ-Qwen2.5-VL-7B, ZwZ-Qwen3-VL-4B.

**2608.03649, "When Do Fewer Visual Tokens Accelerate Multimodal Inference? A Break-Even Study Across Decision Locations and Hardware" (Dou and Tian).** Limitations on p8; no explicit future-work section.
- p8: "The study covers one model family, three datasets, batch size one, two GPU/software environments, and repeated latency on a balanced 120-example conditional workload. The 403-example Full-correct evaluation measures conditional failure avoidance rather than benchmark accuracy and does not characterize Full-error requests. Static is an internal post-vision representative, not a published pruning baseline, and the results do not generalize automatically to production batching or other serving stacks. Decision location is not isolated experimentally because each location is represented by a different policy." P.
- p8: "The Rule's savings concentrate in 19 high-resolution TextVQA examples in the fixed evaluation and six examples in the timing workload; their prevalence in deployment traffic is unknown... Finally, the post-hoc post-vision Oracle and pre-vision routing control different quantities; the 100 − 23.92 = 76.08 percentage-point Oracle gap is not a pre-vision latency opportunity." Y.
- p1 (abstract): "In a 30-example pilot, the two tested autoregressive probes remain slower than Full despite state reuse."; p4: "Both tested autoregressive probes fail observed break-even because their measured mean latency exceeds Full". Y.
- p2: "It does not claim large universal acceleration, learned-router superiority, or direct conversion of the 23.92% Oracle into system speed." Y.
- p6: "None of the three predeclared seeds provides consistent paired-bootstrap or McNemar evidence of a conditional-quality advantage over the Rule."; App. G p13: "The final conclusion is that the trigger provides no measurable improvement; Always Rule remains the representative pre-vision policy." Y.
- p3: "Under a 98.5% monotone-safe validation constraint, however, the selected fixed budget is 100%."; "The non-monotonic rate is 14.02%." Y.
- p7: "High-resolution scene-text images offer the largest observed latency opportunity while also carrying the greatest quality risk." Y.
- p5 (assumption): "The evaluation was frozen before the final closure analyses but had been inspected during earlier development, so we treat it as a fixed conditional evaluation rather than an untouched test set."

**2604.11240, DeSAP: "Decoupled Similarity for Task-Aware Token Pruning in Large Vision-Language Models".** "C Limitations and Broader Impacts", p12–13.
- p12–13: "First, when the text query fails to explicitly highlight the key semantics, our method becomes more dependent on the [CLS]-based salient semantic signal. This limitation is especially noticeable in captioning-style tasks, where the text often provides weak or diffuse semantic guidance. A promising direction is to introduce a dynamic trade-off between salient-semantic and text-semantic pruning ratios, which requires further study." Y, if the model has a usable saliency signal (Gemma's encoder may have no [CLS] token).
- p13: "Second, long textual inputs increase the cost of similarity computation... However, designing a simpler and more efficient text token selection mechanism remains an important direction for future research." Y.
- p3 (finding): "[CLS] attention consistently focuses on broad contextual and salient regions rather than fine-grained local details."; "cross-attention in the early layers of LLMs exhibits a distinct spatial bias towards the image bottom." Y.
- p8 (negative): "FCMA performs similarly or worse when applied to vanilla similarity, which already performs poorly for token pruning." Y.
- Reader's note: Table 3 p7 shows Qwen2.5-VL-7B TextVQA 84.8 → 63.2 at 88.9% pruning, which the p7 text calls "stable performance"; no document benchmark evaluated.

**2609.25635, STD: "Shallow to Deep: Aligning Token Pruning with Stage-wise Roles in LVLMs".** Limitations, p10.
- p10 (full): "Although STD achieves consistent improvements across different LVLMs and tasks, it still has several limitations. First, our method is built on an empirical characterization of stage-wise functional roles in the vision encoder, and its effectiveness may depend on the architectural properties of the underlying visual backbone. Whether the same shallow-to-deep transition pattern holds universally for other encoders or multimodal architectures requires further investigation. Second, while STD is training-free and plug-and-play, it still introduces additional hand-crafted components, such as spectral analysis, Gaussian smoothing, and stability-based triggering, whose hyperparameters may require adjustment under different resolutions, token budgets, or model scales. Third, although STD significantly reduces prefilling cost, it is designed mainly for visual token redundancy in inference and does not directly address other efficiency bottlenecks, such as KV-cache growth or decoding latency in the LLM stage. Finally, our current study mainly validates the method on image and video understanding benchmarks; its robustness on more diverse multimodal settings, such as document understanding, embodied perception, or highly fine-grained visual reasoning, remains an important direction for future work." Y (encoder-specific pattern), Y (hyperparameters), N (KV / decoding), Y (document understanding untested).
- p1–2 and Table 1 (negative finding): "pruning in shallow layers consistently degrades performance"; "Full Multi-layer Pruning" scores below "w/o Shallow Pruning" at every budget. Y.
- p8, Table 8: applying HSA to deeper layers "lowers the POPE score by up to 7.6%". Y.

**2609.36916, MSDG-Prune: "Representation Dynamics Reveal Semantic Saliency and Similarity for Visual Token Pruning in MLLMs".** "5.3 LIMITATIONS", p10; no explicit future-work section.
- p10: "Because MSDG-Prune requires intermediate vision encoder states, it cannot be applied through interfaces that expose only final predictions. Moreover, generalizing our method to new backbones entails analyzing and identifying specific model-dependent components, which requires an in-depth understanding of the model architecture." Y.
- p9 (negative finding): "Query relevance alone performs below random selection at all three retention ratios, showing that similarity to the query embeddings is insufficient as a standalone selection criterion." Y.
- p32 (failure cases): "These cases highlight the difficulty of preserving sufficient evidence for small-object recognition and attribute comparison within a limited token budget, even when selection incorporates query relevance." Y.
- p18: "Foreground recall alone therefore does not determine which window works best in the full pruning pipeline".
- p26: "norm ranking and entropy analysis are performed only when configuring the encoder", with hand-set per-encoder values (ds=650 and ds=849, τ=50).

**2610.24102, "Hierarchical and Query-Aware Visual Token Pruning for High-Resolution LVLMs".** No limitations or future-work section (reader checked the abstract, introduction, related work, method, experiments and conclusion). Body items:
- p4 (untested assumption): "Because the vision-language projector is explicitly trained to align visual features into this exact D-dimensional LLM input space, the projected visual tokens Vi ∈ RP ×D and textual embeddings E reside in a shared semantic space. This alignment allows us to extract a high-fidelity cross-modal similarity signal prior to executing any LLM blocks, incurring virtually zero computational overhead." Y.
- p5: "While the text-matching query score accurately pinpoints question-focused vision tokens, they can be spatially scattered as they lack visual saliency context." Y.
- p5: "relying solely on global cues (α = 1.0) drops POPE from 88.3 to 87.7, showing that the local score is needed for precise object verification."
- Reader's note: at R=10% TextVQA 61.4 → 58.1 (Table I, p5); no document benchmark evaluated.

**2610.33688, "Rescuing Your Pruning: Rethinking Visual Token Pruning and Post-Training Recovery in MLLMs".** No limitations section ("the word does not occur"; reader checked the abstract, introduction, Sections 3–6 and appendices A–G). Relevant statements:
- p3: "Where tokens are removed thus matters more than how many are kept, which motivates accelerating the vision encoder itself in native-resolution MLLMs [5, 41, 42]." P.
- p19–20, App. C.2: "The fit gives a≈ 15.9ms and b≈ 0.067ms per token. Under AIM-10, the LLM processes about 116 tokens, so only about 8ms of its 25.15ms latency still depends on sequence length."; "Once the LLM approaches its floor, token count is no longer a reliable proxy for latency." Y.
- p1: "the vision encoder, not the LLM, dominates prefill time in native-resolution MLLMs, so where tokens are removed matters more than how many: keeping 40% of tokens at the encoder runs faster than keeping 10% at the projector."; p2: "Without training, however, upstream pruning sacrifices fine-grained capabilities."; p2: "Compressing all three stages does not pay off." Y for the latency statement, N for "post-training recovers it".
- p5: "Grounding is even more fragile, collapsing to 4.0 at 10% keep on Qwen2.5-VL-7B and to single digits for every method on LLaVA-OV-1.5-8B." (SAINT OCR retention on Qwen2.5-VL-7B 68.5 at 40% keep → 25.6 at 10%.) Y.
- p8: "Once information loss becomes severe, however, adaptation reaches a ceiling." N.
- p7 (caveat): "One caveat concerns grounding on LLaVA-OV-1.5-8B: after post-training, the dense model itself reaches 150.3 retention relative to the Dense-Free baseline, indicating that the original model is substantially under-trained for grounding."
- p18–19, App. B: "Adapting to a tight budget thus carries over to looser budgets, but not the other way around."
- p1: "We hope these findings offer insights for future research on joint visual token compression."

**QGSA: "Efficient Visual Grounding in VQA via Question-Guided Sparse Attention" (Yadla; file `42_Efficient_Visual_Grounding_.txt`, no arXiv id; see section 12).** Limitations, p9.
- p9: "QGSA requires an additional fine-tuning stage (∼1.5–2 hours on SmolVLM-256M), and for small models the scorer module introduces a substantial inference overhead, increasing latency by approximately 33–50%. While acceptable in larger architectures, this cost is significant when the baseline model is already computationally lightweight." Y.
- p9: "the adaptive budget estimator consistently converges to a nearly uniform allocation (k ≈ 17) irrespective of question type. As a result, QGSA effectively behaves as a fixed-k method on the evaluated dataset". Y.
- p9: "Grounding performance also remains weak, with an IoU of only 0.31%... Furthermore, absolute task accuracy remains close to chance across all benchmarks, making it difficult to determine whether the learned patch selection strategy captures semantically meaningful visual information or reflects incidental correlations in the data." Y.
- p9: "Evaluating QGSA on substantially larger vision–language models, where cross-attention represents a dominant computational bottleneck and reasoning performance is stronger, is likely necessary to fully assess the effectiveness of the proposed approach."
- p8, Sec. 4.7: "In hindsight, a curriculum approach—initially suppressing Lcs to let the budget estimator develop first—might have helped. Alternatively, explicit question-type labels or difficulty annotations as a direct supervision signal would likely be more effective than our current indirect regularisation." Y.
- p6: "Fixing this would require either a more expressive projection head or a training approach that does not rely on the bypass at all—an avenue we leave for future work."; p3: "The train–inference discrepancy this introduces is a known limitation and contributes to the weaker results on the 500M model". Y.
- p7: "The model does not have the capacity to benefit from better patch selection because it cannot reliably answer these medical questions regardless of which patches it sees."
- p11: "The theoretical FLOPs savings do not translate directly to wall-clock gains on current GPU hardware... Custom CUDA kernels for the patch selection step... We leave this as an engineering task for future work."; p7: "even a 76× reduction in cross-attention FLOPs yields only modest wall-clock gains on the order of a few milliseconds." Y.
- p7, Sec. 4.4: "Better grounding likely requires either training on a dataset with spatial annotations or scaling to a model with richer visual representations."
- Reader's caution: base accuracies 3.5%, 1.0% and 0.0%, so the "exact accuracy parity" claim carries almost no information; Table 5 latency 191.7 ms dense → about 295 ms; the reader doubts the "cross-attention" framing for SmolVLM but did not verify it. "Treat the paper as weak evidence."

**Dyna-ViT: "Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers" (Rubab, CVPR 2026 Findings; no arXiv id; see section 6).** Limitations, p7.
- p7: "Dyna-ViT prunes before the encoder without modifying the backbone, which makes it easy to drop in but still requires dense patch embedding. Our evaluation focuses on mid-scale classification; we do not claim large-scale or dense-task results." P.
- p7: "(i) Patch embeddings are still computed densely; (ii) K is fixed per dataset rather than adapted per image; (iii) the saliency proxy is task-agnostic; and (iv) dense-prediction benchmarks such as COCO or Cityscapes are not evaluated in this work... We leave dense-prediction evaluation and broader task generalization to future work." Y for (ii) and (iii) on documents.
- p6: "alignment weakens under more aggressive pruning, consistent with the quantitative trends".
- p2 / p5: "Scaling to large-scale classification and detection/segmentation is left to Sec. 6"; "dense-prediction benchmarks are left for future work". The ImageNet-1k results are "provided in the supplementary material", which is not in the extraction.
- Reader's note: results come from fine-tuning with AdamW on the pruned sequences (p5) despite "parameter-free"; Table 2 baselines (DynamicViT 46.0% on VOC, 1632 s/epoch vs 515 s) look mis-tuned; raw-pixel L2 energy is likely uninformative for white-background documents.

### The readers' shortlists (items that best fit the frozen-Gemma zoom setting; quotes above)

- Reader A: (1) 2610.07729 p8–9, selection "will require selection signals that draw on language-model computation" (AUC 0.5239 prefill-free vs 0.7651 first-token entropy, p7); (2) 2610.07729 p8, finer grids / larger K untested, "adaptive budgets remain future work", no wall-clock, no crop-and-reprocess comparison; (3) 2502.17422 p10, time overhead, multi-region and uncertainty-based combination left to future work; (4) 2504.00654 p9 / p13, "dynamic compression rates" and the untested need to fine-tune the encoder for document VQA; (5) 2511.19820 p8 / p12, alternative cropping-network design and the small-cropper negative result; (6) 2503.19903 p26 / p22, scale selection hard to supervise, DocVQA needs more coverage; (7) 2608.21762 p6, mine labels per backbone (finding, not future work); (8) 2511.21150 p8 / p14, avg-pool OCR degradation and pre-alignment (authors' claims from fine-tuned encoders).
- Reader B: (1) 2610.32664 p17–18, multi-region zoom left for future work; (2) 2610.32664 p1 / p3, pre-answer attention points only in the top layers, diffusely (a frozen cheap pointer remains open); (3) 2610.32664 p13, tight windows lose context at larger budgets; (4) 2604.06912 p7, frozen LLM fusing coarse + local inputs; (5) 2604.06912 p10–11, single-layer selector localizes poorly (3 copied LLM blocks, not ~1M); (6) 2610.33688 p3 with the p19–20 latency-floor fit; (7) 2608.03649 p1 / p8, autoregressive probes slower than Full, Oracle gap "not a pre-vision latency opportunity"; (8) 2609.25635 p10, document understanding left to future work.
- Reader B's cross-paper notes: query-to-visual-token similarity is used as a free signal by 2610.24102 and found "below random selection" alone by 2609.36916; none of the pruning papers (2604.11240, 2609.25635, 2609.36916, 2610.24102) reports a document benchmark, only LookZoom and Q-Zoom evaluate documents and infographics; the reader is not certain whether each "prior work" characterisation (e.g. Q-Zoom's "requires multiple redundant prefilling passes") is the authors' own measurement.


## 30. Prior-art search for encoder early exit and single-prefill self-zoom (Sonnet reader, web, 2026-11-17)

Abstract and HTML pages only, no full PDFs; ICLR 2027 / NeurIPS 2026 OpenReview not searched. Absence claims are medium confidence.

### Prior art: (1) ViT early exit + adapter, (2) single-prefill self-zoom

Searched 2026-11-17 via web search + page fetches (arXiv abs/html, NeurIPS proceedings). "Opened" = the fetch tool returned the page and a small model summarised it for me; I did not read full PDFs. Quotes below are short (tool limit), taken from those fetches. "Snippet only" = seen only in search results.
Not searched/checked: OpenReview ICLR 2027 / NeurIPS 2026 listings directly (no OpenReview page opened), CVPR/ICCV/ECCV proceedings beyond what search surfaced, Google Scholar itself. Only about 12 queries total, so absence claims are medium confidence.

#### IDEA 1: stop frozen ViT at layer k, small adapter distilled to final-layer features, LLM+encoder frozen

### Closest papers
| # | Paper | id / venue | What they do | Frozen? | Wall-clock? | Headline | Difference |
|---|---|---|---|---|---|---|---|
| 1 | FREE: Fast and Robust VLMs with Early Exits (opened abs + html) | arXiv 2506.06884, Jun 2025 | Exits at intermediate layers of the LM decoder of BLIP-2 (ViT-g + OPT/FlanT5); each exit = a trainable "exit transformer" trained adversarially (GAN) to mimic final-layer features | Backbone frozen after fine-tuning; exit transformers trained | Reports speedup only (>1.51x), no absolute ms | ">1.51x" inference speed, comparable accuracy | This is the nearest "intermediate -> final feature mimic" recipe, but in the LM decoder, not the vision encoder |
| 2 | FastVLM: Self-Speculative Decoding (opened abs) | arXiv 2510.22641, IJCNLP-AACL 2025 | Draft from early layers of the VLM + imitation net; verify with full model | not stated | speedups 1.55-1.85x | decode-side | Decoder, not encoder |
| 3 | t-gems: text-guided exit modules for CLIP image encoder (opened abs) | arXiv 2605.17499, ICASSP 2026 | Exit modules on intermediate CLIP image-encoder layers, rate regulariser | not stated | none | none in abstract | Only encoder-side early exit found, but CLIP classification/retrieval, no LLM, no feature-distillation-to-final adapter stated |
| 4 | The Rescue Effect (LRA-EE) (opened abs) | arXiv 2605.26415, May 2026 | Early exit in INT8 CLIP ViT-B/32 with learned gate | n/s | FLOPs only (-13.4%) | +2.44 top-1 | Classification, confidence-gated exit, no LLM |
| 5 | LaCo (opened abs) | arXiv 2507.02279 | Token merging (pixel shuffle) inside intermediate ViT layers of an MLLM | n/s | throughput +15% | | Reduces tokens, does not cut depth |
| 6 | LLaVA-UHD v4 (opened abs) | arXiv 2605.08985, May 2026 | Intra-ViT early token compression after shallow layers + slice encoding | n/s | FLOPs -55.8% (no latency) | | Token compression in ViT; trains encoder; not depth truncation |
| 7 | IPCV (opened abs) | arXiv 2512.18747 | Training-free token pruning inside ViT with reconstruction | training-free | none | | Tokens, not depth |
| 8 | HiDrop (opened abs) | arXiv 2602.23699, ICLR 2026 | Skips shallow LLM layers (late injection), pyramid pruning, early exit of vision tokens in LLM | n/s | training speedup 1.72x, not inference ms | ~90% tokens pruned | LLM side |
| 9 | Sparse Shortcuts / SparseCut (opened abs) | arXiv 2602.00505 | Feeds multi-level ViT features to LLM | n/s | none | | Uses intermediate features for accuracy, not speed |
| 10 | LGViT / ViT multi-exit (snippet only) | arXiv 2308.00255, 2106.15183 | Internal classifiers on ViTs | | ~1.8x | | Classification ViTs, no VLM |
| 11 | FastVID note on penultimate SigLIP layer (snippet only) | arXiv 2503.11187 | Video LLMs use penultimate layer | | | | Layer choice convention, not an exit |

### Verdict: NOT FOUND (as a combination). Confidence: medium (about 65-70%).
- Parts done: early exit with exit-module trained to match final-layer features (FREE, but on LM decoder); early exit in CLIP image encoders (t-gems, Rescue Effect, no LLM); token compression inside ViT (LaCo, UHD v4, IPCV) which cuts encoder cost another way.
- Not found: a frozen VLM ViT truncated at layer k with a small adapter distilled from the full encoder, LLM + encoder frozen, plus measured encoder latency at high resolution.
- Could not check: full text of t-gems (does it distil / adapt?), whether any VLM paper has an ablation "feature layer k vs last" with a trained adapter, the OpenReview ICLR 2027 / NeurIPS 2026 submissions, SigLIP/Qwen-ViT specific truncation papers (search surfaced none). Note the field's de facto "penultimate-layer features" (LLaVA) is a trivial case of using layer L-1 without an adapter.

### Quotes bearing on novelty
- FREE, abs: speeds up "by more than 1.51x" with comparable performance (tool paraphrase). Sec 3.3: "we attach KK exits to the LM component of the VLM" (tool-quoted; typo as given). Exits are in the decoder.
- LaCo (abs, paraphrase): existing methods compress "after the vision encoder"; LaCo compresses in the encoder's intermediate layers.
- t-gems abs: "Early exit methods reduce computational load by utilizing intermediate layers, saving time and memory."

#### IDEA 2: single-prefill self-zoom (low-res page + question -> read answer location from LLM mid-layer attention -> append hi-res crop to SAME sequence reusing KV -> answer; cross-layer KV sharing / prefill skipping)

### Closest papers
| # | Paper | id / venue | What they do | Frozen? | Wall-clock? | Headline | Difference |
|---|---|---|---|---|---|---|---|
| 1 | Q-Zoom: Query-Aware Adaptive Perception for Efficient MLLMs (opened abs + html, first 100k chars) | arXiv 2604.06912, Apr 2026 | Gate decides whether to zoom; SD-RPN (R=3 blocks initialised from layers B+1..B+R, B=18 of Qwen2.5-VL-7B) predicts RoI heatmap from frozen backbone's layer-B hidden states; RoI cropped from hi-res image, re-encoded, "inserted just before the textual query"; "optimized partial-prefill strategy utilizing prefix KV-cache reuse" so coarse context is not re-encoded | Base MLLM frozen in stage 1; optional Post-SFT updates LLM (Qwen only) | Relative throughput only; samples/s on RTX A6000 (4.6 at 512 tok, 2.2 at 2048) | 2.52x (Doc/OCR), 4.39x (hi-res) throughput; +1.1% / +8.1% accuracy | CLOSEST. Does mid-layer intermediate-feature localisation + prefix KV reuse + appended RoI tokens. Differences: needs trained SD-RPN/gate (not LLM attention read-out), KV reuse is of a prefix up to layer B and RoI/user tokens re-run through layers 0..B, not cross-layer KV sharing; no Gemma |
| 2 | InnerZoom (opened abs + html) | arXiv 2606.30084, Jun 2026 | GUI grounding; region from decoder layer 19 attention in same forward pass; fetch unmerged patches of the region from the same ViT pass and inject as KV-only evidence at layers 20-29; no second pass | Stage 1 adapter only, later stages unfreeze decoder | End-to-end latency -31.8%, TFLOPs -29% vs two-pass ZoomIn | OSWorld-G 64.7 | Single forward, mid-layer attention region, but no new hi-res crop (re-uses unmerged features already computed) and trained; GUI grounding, not page QA |
| 3 | Adaptive Visual KV Cache Reuse for Multi-Turn Iterative Reasoning (opened abs + html) | arXiv 2606.26631, Jun/Nov 2026 | Reuses KV of previously re-encoded crops (bank) with position rebinding, inserted into the current cache; for Mini-o3 multi-turn zoom | Frozen, no training | 1.30-1.40x end-to-end; -28% time on VisualProbe | | KV reuse of crops across turns; region chosen by the agent, not mid-layer attention; no single-prefill |
| 4 | FOCUS (opened NeurIPS abstract) | NeurIPS 2025 | Relevance map from KV cache, rank candidate regions, answer on top region | training-free | "3-6.5x less compute" than ZoomEye | | Uses KV for localisation, then a fresh pass on the crop (page says nothing about appending to cache) |
| 5 | MLLMs Know Where to Look (ViCrop) (opened abs) | arXiv 2502.17422, ICLR 2025 | Attention/gradient maps crop; training-free | training-free | latency not on page (a review snippet claims 1-2 s overhead, unverified) | | Two passes, re-process |
| 6 | Zoom-Refine (opened abs) | arXiv 2506.01663 | Model predicts bbox, then refines with crop; two-step | training-free | none | | Two passes |
| 7 | Visual Funnel (opened abs) | arXiv 2512.10362 | ROI found "in a single forward pass" by attention, multi-crop portfolio | training-free | none | | Localisation single pass, crops are new passes |
| 8 | HiDe (opened abs) | arXiv 2510.00054 | Token-wise attention decoupling to locate key tokens, rebuild compact representation | training-free | none (75% less memory) | V* 92.1% | No KV reuse |
| 9 | Zooming without Zooming (R2I) (snippet + abs link only) | arXiv 2602.11858 | Distils zoom into single-pass model, no test-time crop | trained | | | Different |
| 10 | SwiftKV (opened abs) | arXiv 2410.03960 | Prompt tokens skip later layers; later-layer KV computed from an earlier layer's output; distillation | adapted by distillation | prefill FLOPs -25-50% | | Prefill skipping on text LLM, not zoom |
| 11 | POP: Prefill-Only Pruning (opened abs) | arXiv 2602.03295 | Skip deep layers in prefill, full model in decode; tested on Qwen3-VL, Gemma-3 | n/s | prefill up to 1.37x | | General; no zoom |
| 12 | Gemma 3n/4 KV sharing (secondary sources only: InfoQ, Raschka page, snippet only) | n/a | Upper layers reuse KV of layer 23 (E4B: 24 own-KV layers of 42 per Raschka) | | ~2x prefill claim (InfoQ, unverified) | | Architecture fact; no zoom paper found exploiting it |

### Verdict: PARTLY DONE. Confidence: medium (about 60-65%).
- Done: single-forward-pass region localisation from mid-layer signals (InnerZoom layer 19; Q-Zoom layers 18-21; Visual Funnel); inserting a re-encoded hi-res RoI into the sequence just before the query with prefix KV-cache reuse so coarse context is not recomputed (Q-Zoom); KV reuse of zoom crops (2606.26631).
- Not found: (a) reading the location directly from the frozen LLM's own mid-layer attention (no trained RPN) combined with appending the crop to the same sequence and answering in one prefill; (b) any work exploiting cross-layer KV sharing (Gemma 3n/4 E) so that tokens appended later only need layers up to the shared-KV layer / prompt tokens skip upper layers, for zoom; (c) a Gemma-family implementation. Q-Zoom is the main threat: reviewers will cite it for "append crop + KV prefix reuse + mid-layer localisation".
- Could not check: Q-Zoom last 32k chars (appendix, possible Gemma/LLaVA details), full text of FOCUS (whether the crop is appended or re-run), ViCrop layers used, OpenReview ICLR 2027 / NeurIPS 2026 submissions, CVPR/ICCV 2026 papers beyond search hits.

### Quotes bearing on novelty
- Q-Zoom Sec III-C1 (tool-quoted fragments): "we employ an optimized partial-prefill strategy utilizing prefix KV-cache reuse"; RoI tokens "are inserted just before the textual query"; "bypasses redundant re-encoding of the coarse visual context". Sec IV-A: "we freeze the base MLLM and optimize only the newly introduced branch parameters". Table I caption: "Throughput is measured in samples/second on a single RTX A6000 GPU."
- InnerZoom Sec 1: works "without external crops, additional test-time inputs, or a second forward pass"; Sec 4.1: "We attain the target regions from decoder layer 19 and keep the top-3 candidate regions."
- 2606.26631 Sec 4.2: adapted states are "inserted into the current cache, and decoding resumes"; Sec 5.1: "with frozen weights and no additional training".
- HiDe abs (intro of its argument): methods locating regions via attention or tree search "are often inefficient at inference due to multiple forward passes" (from search snippet, snippet only).

#### Pages not opened / snippet only
2308.00255, 2106.15183, 2602.11858 (abs not opened), 2503.11187, InfoQ Gemma 3n article, Raschka KV-sharing page, 2512.12977 (VLCache), 2609.05821 (CONDUIT), 2602.01901 (Q Cache). No page failed to open except the URL-format errors on my first attempts (retried with https).

## 31. Prior-art check for "think longer or look closer" (2026-11-18; web search by a sub-agent, abstract pages and snippets only, NO full texts read; arXiv ids marked "unverified" come from search results)

**Idea checked:** on a frozen VLM with a native thinking mode, treat attention-guided zoom ("look closer") and thinking mode ("think longer") as alternative ways to spend extra test-time compute, choose per question from a first-look confidence signal, and compare against the model's own resolution × thinking grid at measured time.

| Claim | Verdict | Closest work |
|---|---|---|
| A. Per-question choice among direct / zoom / think / both, training-free | PARTLY: the two gates exist separately, no 4-way choice found | Uncertainty-gated attention zoom, training-free: Edge-to-Server (2512.16349, read earlier), LookWise (2603.00171). Entropy-gated selective thinking, training-free: SDR-MCoT (AAAI 2026, unverified). Two-way routers: LazyMCoT (2606.16158, unverified), GPRO (2601.04442, ACL 2026, trained, three-way per step, unverified). Learned think / no-think: TON (2505.16854), R-4B, Omni-AutoThink (unverified). |
| B(i). At low visual budgets, zoom without thinking beats thinking without zoom at far fewer tokens | PARTLY | SPARC (2602.06566, ICML 2026): search-then-reason beats "thinking with images" with about 200× fewer tokens (different comparison, may be trained). "When to Think and When to Look" (2511.15613, CVPR 2026): thinking can underperform instruct mode. No controlled zoom-no-think vs think-no-zoom comparison found. |
| B(ii). Zoom and thinking fix different questions | NOT FOUND directly | Indirect: 2509.25848 ("More Thought, Less Accuracy?") and 2605.20177 (unverified) report mostly perceptual failures that reasoning does not fix. |
| B(iii). Confidence-gated thinking keeps most of the gain at a fraction of the tokens | PUBLISHED (text: 2510.21007, unverified; multimodal: SDR-MCoT) | Ours would be a replication on a new model. |
| B(iv). Zoom + thinking beats the model's best stock setting (max resolution + thinking) | NOT FOUND for a training-free frozen model | Trained "thinking with images" systems (DeepEyes and similar) are close in spirit. |

- **Most dangerous for a novelty claim:** Edge-to-Server and LookWise for the gated-zoom mechanism; SDR-MCoT and 2511.15613 for the thinking side. Whoever joins the two gates is one step from claim A.
- **Defensible statement, if our runs hold:** the first training-free, frozen-model study that treats attention-guided zoom and native thinking as alternatives (and their combination), allocated per question from a first-pass confidence signal, evaluated as accuracy against measured time on the model's own resolution × thinking grid for document, infographic and chart questions. No novelty claim for gated zoom or for gated thinking on their own.
- **Not checked:** OpenReview / ICLR 2027 submissions (no public hits); full texts of every paper above, in particular any equal-time comparisons in Edge-to-Server, LookWise, SPARC, LazyMCoT; DeepEyes, Pixel Reasoner, VLM-R3, ZoomEye, ERGO in this framing; any independent study of Gemma 3n / 4 thinking on vision tasks. **To do before any claim:** read SDR-MCoT, LookWise, SPARC, GPRO and 2511.15613 in full.

## 32. FCoT-VL (arXiv 2502.18512v1, 22 Feb 2025; Li et al., USTC / Huawei Noah's Ark), main text pp. 1–8 read by the main assistant on 2026-11-18 from the PDF the user supplied (text extraction; figures lost; references and appendix, pp. 9–20, not read)

- **Setup:** InternVL2-2B and -8B. Teacher = the same frozen model with all visual tokens. Student = the same ViT and LLM (frozen, shared) + a token-compression module (a 1-D convolution with stride 2; ×2 or ×4 fewer tokens) + its own projector; **only the compression module and the student projector train** ("re-alignment"). Loss = KL(teacher ‖ student) on output logits + cross-entropy on the ground truth. Data: **2M** OCR-like image-text pairs sampled from the teacher (text recognition, image-to-markdown, chart-to-dict); about 24 h on 64 NPUs for the 2B model. Their loss figure: a rapid drop over about the first 0.1M samples, then a long smooth convergence.
- **After distillation alone (their Table 2, InternVL2-2B; DocVQA / ChartQA / InfoVQA):** original 85.90 / 76.24 / 57.66; 50% of tokens 74.27 / 55.24 / 47.86; 25% of tokens 63.40 / 49.20 / 38.76. So with the LLM frozen and 2M samples the distilled student is 11.6 / 21.0 / 9.8 points below its teacher at half the tokens (the introduction says "about 5%").
- **The headline numbers need a second stage:** a "post-train" supervised fine-tuning on instruction data (rewritten in the teacher's style, chain-of-thought augmentation, loss-based re-sampling) plus merging of five checkpoints with Shapley weights. After it, at 50% of tokens: 86.21 / 78.46 / 56.01 (104% of baseline on their 10-benchmark average); at 25%: 83.60 / 75.84 / 52.52. Which weights train in this stage is not stated in the pages read; whole checkpoints are merged.
- **Module comparison (Table 3, 50% of tokens, after a 60k-sample fine-tune):** Q-Former 48.23 / 42.32 / 26.36; CNN 82.60 / 75.04 / 50.89; mean pooling 82.44 / 75.43 / 49.83. CNN ≈ pooling ≫ global queries.
- **Time (Table 5, one Ascend 910B4, ms):** 2B model 782 → 598 (50%) → 553 (25%) on DocVQA, i.e. 1.3–1.4× faster; no comparison with the same model at a lower native resolution.
- **Their stated limits:** text-oriented tasks only; a slight drop remains on very high-resolution tasks such as InfoVQA.
- **Against our refiner (F19 / F23):** shared: same-model teacher with more visual information, frozen ViT and LLM, small convolutional module, KL on output logits, a CNN-vs-other-modules comparison. Different: they reduce the token count and train the projector; we keep the token count, train only a zero-init residual (projector frozen), use the model's own higher budgets as teacher, 4k samples instead of 2M, and compare against the stock budgets at measured time. The self-distillation idea is theirs; ours is a narrow variant.
- **What it implies for "the refiner needs more data":** (1) 4k samples is far below even the 0.1M where their loss stops falling fast, so more data should help ours somewhat. (2) But 2M samples of distillation with a frozen LLM still left a 10–20 point gap to the teacher; closing it took fine-tuning beyond the small module. So more data alone is unlikely to bring a frozen-LLM refiner close to the next budget. Not identical settings (they halve tokens; we keep them), so this is an indication, not a proof.

## 33. Prior-art check for the "look before you think" cascade (2026-11-18; Sonnet agent; VF = full text read, VA = abstract or secondary summary only)

**Idea checked:** training-free cascade on a frozen VLM with a native thinking toggle: (1) low-resolution answer, thinking off, read confidence; (2) if unsure, attention-chosen high-resolution crop as a second turn, thinking off, read confidence again; (3) only if still unsure, thinking on. Claims: (a) the accuracy of the most expensive stock setting at much less thinking / time; (b-i) beats the model's own resolution × thinking grid at equal measured time; (b-ii) beats confidence-gated thinking alone; (c) the zoom turn makes the model skip its own thinking on easy questions.

- **Verdict: the full cascade was NOT FOUND; every stage has a published precedent.** (a) not found; (b-i) not found; (b-ii) partly (gated thinking without zoom is published; the head-to-head is not); (c) not found.
- **Stages 1–2 (uncertainty-gated attention crop, training-free):** LookWise / AdaFocus (2603.00171, VF; gate = mean answer-token probability, threshold 0.96; Qwen2.5-VL-3B, LLaVA-1.5; AOKVQA, POPE, V*, HR-Bench; wall-clock reported; no thinking, no comparison with higher resolution). Edge-to-Server (2512.16349, VF; min-entropy gate; compares with LLaVA-1.5-HD in FLOPs and bytes, not time). LazyMCoT (2606.16158, VF; first-token statistics into a learned gradient-boosted router; grounding with SAM3; per-sample latency; no documents). GapSight (2608.21762, VF; trained router; DocVQA / ChartQA / InfographicVQA; visual tokens only).
- **Stage 3 (gated thinking):** SDR-MCoT (AAAI 2026, **VA only: the AAAI pages block automated access, no arXiv version found**): training-free, entropy-based decision whether a query needs chain-of-thought, plus "step-wise visual enhancement" that strengthens attention to relevant regions "without adding extra tokens" (reads as attention re-weighting, not a crop); about 60% fewer tokens than zero-shot CoT; Qwen2-VL-7B and three others; 8 benchmarks, documents not mentioned. Text-only: 2510.21007 (VA). Trained think / no-think switches: GPRO (2601.04442, VF; PPO, per-token three-way gate, no zoom), TON, R-4B, DualMindVLM (2511.16670, title only).
- **Thinking and looking:** Uncertainty-Guided Lookback (2511.15613, VF; thinking stays on, a look-back phrase is inserted mid-thinking; Qwen3-VL Thinking, InternVL3.5; MMMU etc.; no crop). SPARC (2602.06566, VF; perception stage then reasoning stage; no confidence gate, no thinking toggle). "When Thinking Hurts" (2607.08059, snippets only): answer-token entropy AUROC about 0.49 inside thinking mode against about 0.90 without; supports reading the confidence with thinking off.
- **Closest:** SDR-MCoT for the think gate; LookWise and Edge-to-Server for the gated crop. **Remaining differences:** the ordered three-stage escalation across one model's native resolution and thinking axes; measured wall-clock against the model's own stock grid; document / chart / infographic sets; observation (c).
- **Not checked:** SDR-MCoT's full text (must be read by another route before any claim); OpenReview ICLR 2027 and the NeurIPS / EMNLP / ECCV 2026 lists; appendices of Lookback, AutoTool, AVIS. For (c), a chat-template artefact (reasoning of earlier turns stripped) must be ruled out.
- **Statement that survives, if the run holds:** a measured, equal-time systems comparison and the ordering / combination; no novelty claim for confidence gating, attention crops or gated chain-of-thought as such.

## 34. SDR-MCoT (Tu, Ye, Zhou, Chen, Ouyang; AAAI 2026, pp. 9576–; "Mitigating Low-Quality Reasoning in MLLMs: Self-Driven Refined Multimodal CoT with Selective Thinking and Step-wise Visual Enhancement"), main text pp. 1–7 read by the main assistant on 2026-11-18 from the PDF the user supplied (text extraction; references pp. 8–9 and the appendix not read). Replaces the abstract-level lines of sections 31 and 33.

- **Selective thinking (their Sec. 3.1) is our think gate, exactly.** The model is prompted "Answer the question using a single word or phrase"; the **entropy of the first generated token** is computed in one forward pass; H < θ → direct answer, H ≥ θ → step-by-step reasoning. θ = the average entropy of a small sampled subset. Motivation figure: accuracy falls from 0.97 to 0.24 across entropy deciles (M3CoT, Qwen2-VL-7B). Training-free.
- **Step-wise visual enhancement (Sec. 3.2) is NOT a zoom.** At each reasoning step the post-softmax attention to selected visual tokens is multiplied by a factor α and renormalised; tokens are selected from current attention × a "relative attention" map (attention without answer options divided by attention with options, computed once per sample) after morphological erosion. No crop, no extra tokens, no higher resolution, no second image turn.
- **Setting:** chain-of-thought prompting ("Let's think step by step") on Qwen2-VL-7B, InternVL3-8B, LLaVA-1.5-7B / 13B; not a native thinking toggle. Benchmarks: M3CoT, CoMT, ScienceQA, MMStar, A-OKVQA, V*, HallusionBench, MathVista. **No document, chart or infographic set.** Cost is reported as generated tokens only (Qwen2-VL-7B: No CoT 35.5 tokens / 59.00 average; CoT 172.1 / 57.34; SDR-MCoT 67.9 / 63.69); no wall-clock, no resolution axis, no comparison with a higher-resolution setting.
- **Ablation (their Table 2, Qwen2-VL-7B; tokens, CoMT / MMStar / HallusionBench):** CoT 212.9, 28.37 / 53.62 / 63.76; + selective thinking 74.1, 29.25 / 54.47 / 67.39; + visual enhancement only 216.6, 31.24 / 54.91 / 67.76; both 69.8, 32.39 / 56.39 / 69.12.
- **Related work they cite that we had not listed:** Certainty-Based Adaptive Routing (Lu et al. 2025; perplexity-based confidence routes between short and long reasoning), Fast-Slow Thinking (Xiao et al. 2025; RL), Long or Short CoT (Zhang, Xiao, Cao 2025; trained selector), ICoT (Gao et al. 2025; training-free, inserts high-attention visual tokens at each reasoning step). None read by us.
- **Consequences for P8.** (1) Baseline B2 ("gated thinking alone") IS SDR-MCoT's selective thinking, transplanted to a native thinking toggle; it must be cited as such, and beating it at equal measured time is the only part of P8 that could count as a method contribution. (2) What stays ours if P8 holds: a high-resolution zoom stage between the first look and the thinking stage, with a second confidence read after the zoom; the model's native resolution ladder as a cost axis; measured time to the final answer against the stock resolution × thinking grid; document / chart / infographic sets; the thinking-skip observation. (3) Not ours: first-token-entropy gating of reasoning; the observation that models know which questions are easy; token-count efficiency claims for selective thinking.

## 35. Prior-art check for "pixels are cheaper than thoughts" (2026-11-18; Sonnet agent, about 10 searches; VF = full text / HTML read, VA = abstract or summary only)

**Claims checked (from F37):** (1) fewer visual tokens → longer reasoning, more visual detail → less; (2) hence reducing visual tokens can make a thinking VLM slower end to end, the lowest resolution being the slowest setting; (3) choose the visual budget to minimise total time including reasoning; (4) thinking length / skipping as a resolution-dependent uncertainty signal.

- **(1) is PUBLISHED as a fact on one model.** Bae et al., arXiv 2511.21397 (VF, appendix D.2 / Fig. 9): Qwen3-VL-Thinking on their Idis benchmark, images resized to 128–2048 px (128–2048 visual tokens): "Reasoning length decreases consistently as the number of visual tokens increases"; explained as the model being unable to "fully perceive the scene, leading to overthinking". A side analysis in a distractor paper; one model; no time measurement; no link to efficiency or pruning.
- **"Decode dominates" is PUBLISHED for non-thinking models.** "Seeing is Free, Speaking is Not", arXiv 2607.09520 (VF, first 100k characters): InternVL3-1B / 2B, Qwen2-VL-2B, Qwen2.5-VL-3B, Gemma-3-4B on a Jetson; decoding is 86–97% of energy; an output token costs 11–39× an input token in time; output count correlates with wall-clock at r = 0.981; removing all visual tokens saves at most about 10%. Output length against resolution (224–896 px) is mixed and non-monotonic there (e.g. 271 / 398 / 371 / 371 and 146 / 102 / 107 / 109 tokens). No thinking models; never shows pruning making things slower.
- **(2) NOT FOUND as stated.** Ingredients: AwaRes, arXiv 2603.16932 (VF, partial): "latency is dominated by long reasoning trace rather than the visual token budget per round"; "When Do Fewer Visual Tokens Accelerate Multimodal Inference?", arXiv 2608.03649 (VA): fewer tokens do not guarantee lower latency (encoder cost, decision overhead; not output length); VisionThink, arXiv 2507.13348 (VF, partial): slower than baseline on ChartQA through re-requests.
- **(3) PARTLY.** Adaptive-resolution methods choose resolution for accuracy and time (VisionThink, AwaRes) but not as a trade between visual and thought tokens; no paper found that evaluates pruning / merging methods by time to the final answer in thinking mode. "Inference Optimal VLMs", arXiv 2411.03312 (VA), argues the opposite for non-thinking models (very few visual tokens, bigger LLM).
- **(4) PARTLY.** ThinkWise, arXiv 2611.18685 (VF): an attention-to-image ratio as perception proxy inside a trained length reward; no resolution sweep. "More Thinking, Less Seeing?" (2505.21523, VA) and 2511.15613 (VA) tie long reasoning to weak visual grounding.
- **Most dangerous:** Bae et al. for the bare fact; "Seeing is Free, Speaking is Not" for the framing.
- **What would remain new, only if our own data shows it:** measured end-to-end time to the final answer across visual budgets for a thinking VLM, with the lowest budget the slowest; a measured exchange rate (thinking tokens saved per visual token added, including skip rates) on document / chart / infographic sets; token-reduction settings re-evaluated in thinking mode by time to answer; a budget choice that minimises total time.
- **Not checked:** OpenReview ICLR 2027 / NeurIPS 2026; UniPruneBench, VTC-Bench, 2502.11501; model reports of Gemma 4, Qwen3-VL, InternVL3.5; the tails of the long HTML pages; several ids with 2610–2611 prefixes were taken at face value.

## 36. Landscape scan: VLM evaluation on Central Asian languages (2026-11-20; Sonnet agent; cards and READMEs opened unless marked; several papers behind HTTP 403 not read)

Asked because the user considered rescoping to Central Asian VLM benchmarks.

- **Kazakh is taken by ISSAI (Nazarbayev University).** Qolda vision benchmarks via QoldaEvalKit (IEEE Access 2026, paper not opened): Kazakh versions of RealWorldQA 765, MMStar 1,500, MathVista 1,000, MathVision 3,040, MMBench 4,329, AI2D 3,088, OCRBench 441, BabyVision 388; datasets gated on Hugging Face; construction method (translated or native) not stated. Models: Qolda (InternVL3.5-4B base), Qolda-AVL 5B / 9B / 34B (Qwen3-VL base), Qwen3.5-*-Kazakh; Oylan (product). Kazakh against English for Qolda-AVL-34B: OCRBench 53.97 / 79.20, RealWorldQA 55.42 / 71.76, MMBench 90.18 / 90.43, MMStar 72.50 / 75.93: a large gap for text in images, small elsewhere. Only ISSAI's own models are on the cards.
- **KazakhOCR** (arXiv 2603.13238, AbjadNLP @ EACL 2026; public `henrygagnier/kazakh-ocr`): 7,219 synthetic rendered images in Arabic, Cyrillic and Latin script; 600 evaluated. Character error rate, Arabic / Latin / Cyrillic: Qwen2.5-VL-7B 35.5 / 26.4 / 5.3; Llama-3.2-11B 37.3 / 21.6 / 18.2; Gemma-3-12B 72.5 / 31.0 / 25.7; Tesseract 15.0 / 11.4 / 4.3.
- **ALM-Bench** (MBZUAI, CVPR 2025, public, CC BY-NC): the only multilingual set found with Central Asian image questions: Kazakh 282, Uzbek 204, Kyrgyz 209, Tajik 210 (no Turkmen). CVQA and Kaleidoscope have none.
- **Other:** HordeVision (Kazakh VLM, gated, snippet only); uzocr-8b (Uzbek page OCR on Qwen3-VL-8B, preprint, snippet only); KOHTD (Kazakh handwriting, no VLM evaluation); KazMMLU and similar are text-only.
- **Gaps the scan rates as probably real:** any Uzbek / Kyrgyz / Tajik / Turkmen VLM benchmark beyond the ALM-Bench slices (about 85%); **accuracy against latency / tokens for small VLMs on these languages (about 85%)**; real Kazakh Latin-script and Kazakh–Russian mixed documents (about 80%); native Kazakh document VQA (about 70%); Kazakh charts and scene text (about 60–65%).
- **Calibration:** workshop / Findings papers of this kind have roughly 1k–5k human-verified items and 5–10 models; KazakhOCR (600 images, three models) is the floor.
- **Not accessed:** the Qolda papers, the gated ISSAI datasets, per-language ALM-Bench scores, official language lists of Gemma 4 and Qwen3-VL.
