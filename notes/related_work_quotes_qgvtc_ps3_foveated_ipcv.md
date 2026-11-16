# Four-paper extraction report: QG-VTC, PS3/VILA-HD, Foveated Compression, IPCV

I read all four files completely. No pages are missing. Quotes are verbatim, with line-break hyphenation fixed only. Page numbers are the "PAGE n" markers in the extractions.

Table reliability:
- QG-VTC Table 3: the check-mark columns are garbled into "!" characters, so I give my reconstruction.
- PS3 Table 1: the row labels are partly lost, so I give only the rows I could attribute.
- Figure content is missing everywhere. This matters most for IPCV Fig. 5 (the l_p sensitivity curves), which exists only as a caption and the text of §5.4.

Short verdict:
- No paper is our method. IPCV and QG-VTC overlap on "reduce inside the ViT". PS3 overlaps on "question-conditioned selection of high-res regions with a measured ViT-latency win". Foveated Compression overlaps on "merge vs full resolution, mixed-resolution sequence, frozen backbone, self-distillation".
- Only QG-VTC and IPCV reduce inside the ViT, and both are low-res-input. PS3 never feeds all high-res patches through shallow layers. Foveated Compression runs the full encoder at full resolution and does not claim an encoder saving.
- Foveated Compression is the closest on merge, supervision and frozen backbone. Its limitation section says its selector is weak because it has no LLM signal, and that finding bears directly on our selector.

---

## 1. QG-VTC (arXiv 2504.00654v1)

### Verbatim quotes

**Abstract (p1)**
> "QG-VTC employs a pretrained text encoder and a learnable feed-forward layer to embed user questions into the vision encoder's feature space then computes correlation scores between the question embeddings and visual tokens. By selecting the most relevant tokens and softly compressing others, QG-VTC ensures fine-tuned relevance to user needs. Additionally, a progressive strategy applies this compression across different vision encoder layers, gradually reducing token numbers."

**Introduction (p2), the paper's own critique of late compression**
> "Secondly, compression also occurs too late, missing opportunities to reduce computational load earlier in the vision encoder itself."

> "To overcome the above limitations, we propose a novel visual token compression method named QG-VTC which operates internally and hierarchically within the vision encoder. By computing the similarity between visual tokens and the question text embedding, highly pertinent visual tokens are identified and selected. After that, the other less pertinent visual tokens are softly recycled according to attention scores between them and previous selected tokens."

> "More crucially, it significantly reduces the computational load of the vision encoder itself, which is essential when processing high-resolution images."

**Contributions (p2), item (h)**
> "We propose QG-VTC, a method for question-guided visual token compression. It selectively retains the most relevant visual tokens based on the user's question and merges less relevant ones using weighted averaging. This approach drastically reduces token count with minimal loss of image information."

> "Our method integrates a question-guided visual token compression module into the vision encoder using a hierarchical strategy. This approach preserves local image details while leveraging deep, semantic-rich information, reducing computational load on both the LLM and vision encoder itself."

> "Notably, we match performance with only 1/8 the visual tokens and roughly 30% of the original computational load."

**Related work (p3)**
> "Chen et al. (Chen et al., 2024) leverage the similarity between the question text and visual tokens to recover visually meaningful tokens with important text information while merging other less important tokens. FocusLLaVA (Zhu et al., 2024) achieves coarse-to-fine visual token reduction by employing a Vision-Guided Sampler between the projector and the LLM, as well as a Text-Guided Sampler within the LLM. These works all perform token compression after the vision encoder."

> "Compared to previous works, our method differs in two key aspects: firstly, it selects the most pertinent visual tokens based on their relevance with the question and softly recycles less relevant ones using attention scores, minimizing information loss; secondly, it performs internal and hierarchical compression within the vision encoder, achieving lower computational costs at equivalent compression ratios."

**§3.1 Overview (p4)**
> "We propose QG-VTC, which reduces visual tokens within the vision encoder through a hierarchical compression approach based on user's question."

> "Our method essentially leverages textual tokens to perform fine-grained compression and selection of visual tokens across multiple intermediate layers of the original vision encoder. Both the original vision encoder and text encoder are derived from the CLIP model (Radford et al., 2021)."

**§3.2 Compression module (p4)**
> "The < text_CLS > token encapsulates the user's question information. Having been aligned to the image space through the MLP Layer, it can be directly projected into a query vector using the W Q. According to Equation 4, this query vector is then used to compute the correlation score(C) with the K matrice of N visual tokens, which reflects the relevance of each visual token to the user's question."

> "Based on the correlation score, the N + 1 visual tokens are divided into two parts: the first part consists of the < CLS > token and the top n visual tokens with the highest correlation scores (the ones that need to be retained), while the second part comprises the tokens with the m lowest correlation scores (the ones that need to be compressed)."

> "To minimize the loss of global information, the compression module employs an Attention-Score(A) weighted averaging approach to incorporate the m least significant visual tokens back into the n + 1 retained tokens."

**§3.3 Vision encoder, the layer choice and the argument against shallow layers (p4)**
> "CLIP-ViT/14 features a 24-layer Transformer architecture, and above compression module can be implemented based on any of these 24 layers. Several studies (Ganz et al., 2024) have indicated that the shallow layers of ViT are more focused on capturing low-level and local visual features, which exhibit weak correlations with semantics, whereas the deeper layers are more inclined to extract higher-level and more abstract visual features. Therefore, we have positioned the compression module within the deeper layers of ViT."

**§3.3 (p5), hierarchy and FLOPs**
> "Therefore, within the deeper layers of ViT, we adopt a hierarchical compression approach, which can be understood as a gradual compression method."

> "More importantly, by incorporating hierarchical compression, we can significantly reduce the computational load of the visual encoder itself, and consequently enhancing overall computational efficiency."

> "When the image resolution is 336 × 336, the detailed information regarding the hierarchy and the number of compressions is presented in Table 1."

**Table 1 (p5)**, layer schedule. Layers 0-11 keep 576 tokens. Layer 12 (question-guided) outputs 492, 14 gives 408, 16 gives 324, 18 gives 240, 20 gives 156 and 22 gives 72. The odd layers 13 to 23 run no compression. Caption: "'Question' shows if the question ('Y' for yes, 'N' for no) is used to guide compression."

**§4.2 Implementation (p5-6)**
> "We adhere to the two-stage training strategy, where we first pretrain the Projector and the MLP Layer depicted in Figure 1 using the LCS-558K subset (Liu et al., 2024a). Subsequently, we fine-tune both the Projector and the LLM(LoRA) using the LLaVA-Instruct-665K dataset (Liu et al., 2024a). Notably, we adapted the LLaVA-Instruct-665K dataset to ensure that each image corresponds to only one question, implying that the model needs to re-select visual features in response to each single question provided."

**Appendix B, Table 4 (p12)**
> "MLP Layer Open / LLM Freeze LoRA / Vision_encoder Freeze / Text_encoder Freeze / Projector Open"

> "Both the pretraining and fine-tuning process are implemented on 2 NVIDIA A6000 GPUs."

(The compression module's W_Q/W_K/W_V come from the CLIP attention layers, which are frozen. Only the MLP layer, projector and LoRA train.)

**§4.3 Compute (p6)**
> "Taking the VQAT dataset as an example, we investigates the relationship between performance and computational load during the compression process, using the original model as the baseline. 10 samples are randomly selected to compute the average computational load during inference."

> "For instance, when the number is 72, QG-VTC maintains 98.69% of the baseline performance, while the average computational load is only 30% of the baseline."

**Table 5 caption (p14)**
> "Table 5: Computational Load on a single NVIDIA A6000 GPU."

(TFLOPs only, no wall-clock. Baseline 576 tokens averages 9.67 TFLOPs, 72 tokens averages 2.90.)

**§4.5 Ablations (p7)**
> "A1 represents placing the compression module in the early layers of the vision encoder. Its suboptimal performance demonstrates that low-level visual features exhibit weak correlations with semantics. At this stage, semantic features are unable to effectively pick out the relevant visual features."

> "In experiments A4 to A6, we modify the hierarchical compression approach to a single-step method, where visual tokens are directly compressed from 576 to 72. The results show that later single-step compression improves model performance but increases computational cost. In contrast, multi-step compression can achieve better performance with a lower computational load than single-step methods."

**Table 3 (p8)**, GQA / VQAT / POPE, all compressing to 72 tokens. R is the theoretical vision-encoder FLOPs ratio. The "Question" and "Recycle" columns are garbled, so the marks are my reconstruction from the §4.5.2 text.

| Row | Layers | R | Question | Recycle | GQA | VQAT | POPE |
|---|---|---|---|---|---|---|---|
| A1 | 1-3-5-7-9-11 | 36.87% | yes | yes | 54.83 | 47.89 | 80.22 |
| A2 | 12-13-14-15-16-17 | 68.46% | yes | yes | 56.81 | 55.01 | 82.07 |
| A3 | 17-18-19-20-21-22 | 86.88% | yes | yes | 57.32 | 54.48 | 81.97 |
| A4 | 12 | 59.47% | yes | yes | 53.48 | 50.39 | 77.76 |
| A5 | 16 | 74.21% | yes | yes | 53.31 | 53.61 | 79.18 |
| A6 | 20 | 88.95% | yes | yes | 57.16 | 55.39 | 81.22 |
| A7 | 12-14-…-22 | 77.36% | no | no (pure prune by CLS score) | 56.31 | 55.18 | 80.43 |
| A8 | 12-14-…-22 | 77.36% | no | yes | 56.68 | 55.85 | 81.27 |
| A9 | 12-14-…-22 | 77.40% | yes | no (pure prune) | 57.25 | 56.06 | 81.41 |
| QG-VTC | 12-14-…-22 | 77.40% | yes | yes | 58.49 | 57.44 | 82.32 |

- A4 to A6 are single-step compression from 576 to 72 tokens at one layer (12, 16, 20).
- The A1 row has an R of only 36.87% but is clearly worst on VQAT (47.89 vs 57.44).
- A1 compresses at layers 1, 3, 5, 7, 9, 11, with the question embedding in the loop.

**Component ablation (p8)**
> "In A7, rather than utilizing user's question as guidance during the compression process, the < CLS > token of the image itself is employed to calculate the correlation score as illustrated in Figure 2. ... A9 indicates that user's question is utilized as guidance during the compression process, but similar to A4, it remains a purely pruning procedure."

> "As demonstrated by these experiments, both 'Question' and 'Recycle' play crucial roles in compression process, thereby validating the effectiveness and rationality of QG-VTC."

**Conclusion and limitations (p8-9), item (g)**
> "From the perspective of computational efficiency, while maintaining comparable performance to the original, QG-VTC can reduce the computational load of the visual encoder and the overall model to 77% and 30% of the original, respectively. We aspire to apply our methodology in the construction of a document-based intelligent question-answering system, which highly relies on high resolution visual information and will be the focus of our future research endeavors."

> "Secondly, constrained by hardware and computational resources, we have not yet discussed the scenario involving high-resolution inputs, especially for document related VQA tasks, which may necessitate fine-tuning of all parameters within the vision encoder."

> "Firstly, our approach compresses visual information using a predefined compression rate. However, in practical applications, we have observed that for certain tasks, less refined visual information may be sufficient or alternatively, additional visual information may be necessary to provide satisfactory answers."

### Checklist (QG-VTC)
- **Reduction inside the ViT:** yes, in the ViT's own layers (p3-5).
- **Layers:** 12, 14, 16, 18, 20, 22 of a 24-layer CLIP ViT-L/14 (Table 1, p5). The authors argue the compression belongs in deep layers (p4). Layer 12 is the earliest step in the final design, so nothing shallow.
- **Early-layer ablation:** A1 compresses at layers 1-11 and is worst, with R = 36.87% (Table 3, p8).
- **Question-conditioned:** yes (p4). The CLIP text-encoder CLS embedding passes through a trained MLP, becomes a query through the frozen W_Q, and is scored against the ViT's own keys K of the current layer.
- **Features read:** the ViT's current-layer keys, which are deep, single-resolution features. Nothing shallow, nothing high-res.
- **Drop, merge or mixed:** hybrid (p4). The top-n tokens are kept, and the m low-scoring tokens are folded into the kept ones by attention-weighted addition (Eq. 5). The ViT sequence shrinks progressively. This is not mixed resolution.
- **Positions:** not discussed.
- **Input resolution:** 336x336, 576 tokens (p5). High resolution is explicitly out of scope: "we have not yet discussed the scenario involving high-resolution inputs" (p9).
- **Frozen / trained:** ViT, text encoder and LLM base frozen. MLP layer, projector and LLM LoRA (r=256) trained (p12). This is LLaVA-1.5-7B.
- **Supervision:** next-token cross-entropy on LLaVA-Instruct-665K. No self-supervision from a full-resolution model, and the data is changed to one question per image (p6).
- **Measured time:** none. TFLOPs only (Table 5, p14, one A6000), averaged over 10 samples. No wall-clock.

### Judgement (QG-VTC)
No, it is not our method. It shares two ideas with ours: question-guided selection and in-ViT token reduction.

**Overlaps**
- Reduction happens inside the ViT.
- The question conditions it.
- Low-scoring tokens are merged rather than dropped.
- The vision tower is frozen.

**Does not overlap**
- No high-resolution input (stated as a limitation).
- No shallow-feature selector. It argues the opposite: compress in deep layers because shallow features are not semantic enough. The ablation A1 (all compression at layers 1-11) supports that claim in its setting.
- The question is not read against high-res shallow patches.
- No coarse-grid mixed resolution (the token set shrinks monotonically).
- It trains the projector and LoRA on the LLM, so the LLM is not frozen.
- Supervision is plain instruction tuning, with no self-distillation from a full-resolution run.
- There is no wall-clock measurement.

**Why this matters to us:** a reviewer will cite it as "question-guided in-encoder compression exists". Its A1 result is a published negative signal against selection from early features. We need to show shallow high-res features suffice. Our setting differs in that the high-res patches make shallow features locally informative, and a trained selector, not the raw CLIP key, reads them.

---

## 2. PS3 / VILA-HD (arXiv 2503.19903v2)

### Verbatim quotes

**Abstract (p1)**
> "PS3 ... is pre-trained by selectively processing local regions and contrasting them with local detailed captions, enabling high-resolution representation learning with greatly reduced computational overhead. The pre-trained PS3 is able to both encode the global image at low resolution and selectively process local high-resolution regions based on their saliency or relevance to a text prompt."

> "...achieve better efficiency than latest token pruning approaches."

**Introduction (p2), Figure 1 caption**
> "PS3 is able to both encode low-res features and efficiently process high-res information of 4K-resolution images via top-down patch selection, i.e., selectively processing relevant patches based on any text prompt."

**§2.2 Model design, the closest part (p4-5)**
> "We design the model such that given a high-res image, it can 1) extract low-res global features, 2) select local regions based on saliency or their relevance to an input text prompt, and 3) extract high-res features of the selected regions."

> "Stage 1: Low-res feature extraction. We use the same vision transformer (ViT) architecture as SigLIP-SO400M [122] to extract low-res features. The image is resized to 378×378 which corresponds to 27×27 output tokens."

> "Stage 2: Top-down or bottom-up patch selection. In this stage, the model selects important regions either based on their relevance to a text prompt (i.e., top-down selection) or based on the saliency of the region itself (i.e., bottom-up selection) [128, 11]. ... To achieve this, the model predicts a selection score for each spatial position of the image by calculating the cosine similarity between the low-res visual features (from Stage 1) and the embedding of the prompt."

> "The selection score is calculated with low-res features only, making it infeasible to locate fine-grained details. To alleviate this issue, we predict additional high-res selection score following the same process but with auxiliary high-res features extracted by a light-weight encoder. The light-weight encoder is a ConvNeXt [68] model with only 3 blocks and extracts features at 1512 resolution. The high-res and low-res selection scores are then interpolated to the same size and averaged as the final score."

> "Stage 3: High-res multi-scale feature extraction. ... The model first resizes the high-res image to a set of pre-defined scales and patchifies each. For example, we use three scales of 756×756, 1512×1512, and 3780×3780 ... Then for each scale, top-k patches with the highest score are selected."

> "Scale-aware positional embedding. After embedding each selected patch with the same patch embedding module as in Stage 1, we then add positional embedding for each token by interpolating the original low-res positional embedding and selecting the positional embeddings that correspond to the selected patches. On top of that, we add a scale-specific positional embedding to tokens from each scale such that the ViT is able to discriminate tokens from the same spatial position but different scales."

> "High-res feature extraction with low-res KV cache. The selected tokens from different scales are gathered and simultaneously processed by the same ViT as in Stage 1. To make the local high-res features aware of the global visual context, we augment the keys and values in the self-attention layers with the keys and values from the corresponding layer in the low-res feature extraction stage, similar to the KV cache in modern LLMs [79]."

**Figure 4 caption (p5)**
> "In Stage 2, based on the low-resolution features as well as auxiliary high-resolution features extracted by a light-weight encoder, the model selects local regions that are either relevant to a text prompt (top-down selection) or salient by themselves (bottom-up selection). In Stage 3, the model processes multi-scale high-res patches from the selected regions with the same encoder from Stage 1."

**§2.3 Training signals (p6-7), item (e)**
> "PS3 is pre-trained to jointly learn 1) detailed visual representation through localized contrastive loss and 2) top-down and bottom-up patch selection from box supervision."

> "To learn top-down patch selection, we supervise the selection score with the ground-truth bounding box that corresponds to the local caption. Specifically, we treat it as a binary semantic segmentation problem, ... A position-wise cross entropy loss as well as a DICE loss [90] is then optimized between the selection score map and the ground-truth map."

> "Both the ViT backbone in PS3 and the text encoder are initialized with the pre-trained SigLIP."

**§3.1 VILA-HD, text conditioning (p8)**
> "For top-down selection, since we need to select regions that can help answer the user's question, instead of using the text embedding from the SigLIP text encoder as the prompt, we use the latent embedding of the last token in the user's text input from the last layer of LLM as the prompt embedding. This is inspired by LISA [54] which uses the same embedding for reasoning segmentation. Finally, the selected high-res patches are encoded by Stage 3 of PS3 and sent to LLM after the text tokens, from which the following text generation resumes. We also add an additional positional embedding to the high-res features before sending them to LLM such that LLM is aware of the spatial positions of the selected patches"

**§3.2 and Appendix D, selector training (p9, p39)**
> "Note that this data does not have answers to the questions so we do not optimize the next-token-prediction loss on this data."

> "Since the high-res patch selection is dependent on the latent embedding of the previous tokens, we cannot train next-token prediction for every token in parallel. Therefore, in training, we first run LLM on the low-res vision features and the text tokens to get the last-layer embedding of the last token, use it to extract high-res vision features, and then run LLM on the full sequence again for next-token prediction."

**Appendix C, frozen/trained (p39)**
> "VILA-HD uses PS3 as the vision encoder, a two-layer MLP with 2×2 spatial-to-channel reshaping as the projector, and Qwen2 [115] as the LLM. While the training pipeline of NVILA consists of five stages, we only use stage 1, 3, and 4 in training VILA-HD in this section, where stage 1 only trains the projector, stage 3 trains the trains the LLM and the projector, and stage 4 trains the whole model."

**§6.3 Latency vs pruning (p19-20), item (f)**
> "We compare the efficiency of PS3 on high-res images with state-of-the-art token pruning methods for MLLMs including ToMe [8], FastV [17], and VisionZip [117]. ... All the baselines use PS3 as the vision encoder for a fair comparison but instead of using the PS3 patch selection module, they use PS3 to process the whole image and prune the tokens in their own way."

> "First of all, we can see that PS3 achieves similar efficiency on the LLM backbone when pruning the same number of tokens, while significantly reduces the ViT latency (e.g., 0.286s → 0.096s when selecting 25% patches at 1512 resolution). This is because PS3 reduces the tokens in both ViT and LLM while other methods only prune the tokens in LLM. This advantage is especially important for 4K-resolution images where the ViT latency dominates the LLM latency. For the same reason, the previous methods all run out of memory on 4K resolution images while PS3 is able to process 4K resolution efficiently."

> "the previous methods are heuristic-based, either merging visual tokens based on their similarities or pruning tokens based on the attention score in the vision encoder or LLM backbone, while PS3 adopts a learning-based approach to select important or relevant visual tokens, which is more accurate than heuristic-based methods given enough data. On the other hand, unlike previous methods such as ToMe and VisionZip that are prompt-agnostic, PS3 is able to select patches based on the user prompt which can be more accurate."

**Table 6 (p20), rows I can reconstruct reliably.** Columns: method, Select(Test), ViT latency, LLM latency, then the benchmarks.

| Method | Select | ViT lat. | LLM lat. | Avg |
|---|---|---|---|---|
| Full (1512) | 100% | 0.286s | 0.375s | 77.1 |
| FastV | 50% | 0.286s | 0.264s | 74.6 |
| VisionZip | 50% | 0.286s | 0.260s | 70.2 |
| PS3 | 50% | 0.167s | 0.260s | 75.2 |
| FastV | 25% | 0.286s | 0.185s | 66.6 |
| VisionZip | 25% | 0.286s | 0.180s | 67.4 |
| PS3 | 25% | 0.096s | 0.180s | 71.9 |
| Full (3780) | 100% | 1.812s | OOM | - |
| PS3 | 20% | 0.417s | 0.383s | 76.9 |

- All methods at 3780 except PS3 are OOM.
- ToMe rows are also present. At 25% on 1512, ToMe averages 59.9.
- No GPU is named in the text I read. I found none via grep for A100/H100/GPU after p15.

**Table 2 (p15), 4KPro latency**
> "VILA-HD-4K 18% 1.22s 71.0 ... VILA-HD-4K 35% 1.78s 75.8 ... Qwen2-VL-7B-Instruct† [102] - 3.61s 71.0"

> "By selecting fewer patches (e.g., 18%), VILA-HD-4K still maintains superior performance of 71.0% while enjoying only 1/3 of the latency comparing to Qwen2-VL."

**§7.2 Selector quality ablation (p21-22) and Table 9**
> "We compare the performance of using random, bottom-up, and top-down patch selection, as shown in Table 9. We report benchmark accuracy as well as the patch recall rate which evaluates how many patches out of the ground-truth region are selected at test time."

| Selection | Select train/test | Recall | Avg acc |
|---|---|---|---|
| Random | 44% / 44% | 43.7% | 52.3 |
| Bottom-up | 44% / 44% | 87.4% | 59.7 |
| Top-down | 44% / 44% | 91.2% | 61.0 |
| Random | 44% / 100% | 100% | 56.5 |
| Top-down | 44% / 100% | 100% | 61.9 |
| Top-down | 100% / 100% | 100% | 63.2 |

This is a learned-vs-random comparison. PS3 has no oracle-selector row.

**§4.3 (p12), selection value depends on the task**
> "We observe that the improvement is especially significant for tasks that has dense visual information and requires processing most parts of the image such as document understanding in DocVQA. On the other hand, tasks such as TextVQA and RealWorldQA which only require understanding of local regions only have minor performance drops (2.0% and 1.2%, respectively) when we select only 20% of the high-res patches."

**§8 Related work, PS3's positioning (p25), item (h)**
> "However, these methods still need to process the whole image in the ViT, resulting in large ViT latency especiall for high-res images and making it unable to scale up to 4K resolution."

> "Furthermore, all the previous methods exhaustively process every pixel in the high-res images without any saliency-based or prompt-aware region selection, leading to extreme inefficiency and rendering them unable to process ultra-high resolution such as 4K resolution."

**§9.1 Limitations (p26), items (g) and (e)**
> "In the current model, patch selection is supervised by labeled bounding boxes of salient regions. This can have several drawbacks. ... All these issues can be addressed by using, for example, reinforcement learning instead of supervised learning where the model learns to find an optimal patch selection strategy itself in order to maximize the downstream performance."

> "On the other hand, the current patch selection only select important regions and process all the scales in those regions, while it is usually the case that not all the scales need to be processed. Learning to select which scale to process is hard to be supervised because of lack of labeled data."

### Checklist (PS3 / VILA-HD)
- **Reduction inside the ViT:** not in the sense of dropping tokens at a layer. High-res tokens are only ever created for the selected patches (Stage 3, p5), so the ViT never sees the non-selected high-res patches. Selection is made before any high-res ViT pass.
- **Layers:** no layer-depth ablation. The ViT runs on selected patches from layer 0.
- **Question-conditioned:** yes (p8). VILA-HD uses the last-layer LLM hidden state of the last text token as the prompt embedding, so the LLM runs once on low-res tokens plus text first, then selection, then a second pass. At pretraining, the SigLIP text-encoder embedding is used.
- **Features read by the selector:** the low-res SigLIP output at 378 (27x27 tokens) plus a 3-block ConvNeXt at 1512 resolution (p5). The two scores are interpolated and averaged. No shallow ViT features, and no ViT pass over the full high-res image.
- **Drop, merge or mixed:** multi-scale selection of the top-k patches (p5), plus the global 378 token set. High-res tokens from different scales are concatenated, each with a scale-specific position embedding (p5), and the LLM gets an added position embedding for the selected patches (p8). This is mixed resolution with token drop, with no merging of the non-selected regions.
- **Input resolution:** up to 3780x3780 (4K). High resolution is the core scope.
- **Frozen / trained:** nothing frozen in the final training. Stage 4 trains the whole model (p39). PS3 is itself pretrained from SigLIP on 75M images / 282M region-caption pairs (p3).
- **Supervision:** contrastive loss on local captions plus bounding-box segmentation loss (CE + DICE) on the selection map (p6-7), and fine-tuning with question-box pairs generated by LLaMA-3.1 from captions (p9). No self-supervision from a full-resolution run.
- **Measured time:** yes. ViT and LLM latency in seconds at 1512 and 3780 (Table 6), and end-to-end latency in Table 2. The GPU is not named in the text I read.

### Judgement (PS3 / VILA-HD)
No. It is a different mechanism, with a similar goal and a similar headline claim.

**Overlaps**
- Question-conditioned selection of high-res regions.
- Mixed-resolution tokens go to the LLM in one set. VILA-HD runs the LLM twice during training, once on low-res tokens to get the query for selection and once on the full sequence.
- An explicit statement that pruning in the LLM or after the ViT leaves the ViT latency untouched, and that this latency dominates at high resolution.
- Measured ViT latency drops (0.286s to 0.096s).

**Does not overlap**
- The selector reads a low-res (378) pass plus a 3-block ConvNeXt at 1512, not shallow ViT layers over all high-res patches.
- The non-selected regions are dropped, not merged to a coarser grid.
- It needs a large pretraining of the whole encoder (75M images).
- Everything is trained, with no frozen ViT or LLM.
- Supervision is boxes from SAM and MLLM captioning, not self-supervision from the model at full resolution.
- The selection query comes from the LLM, which needs an extra LLM pass.

**How it positions against us:** its "selection from low-res plus lightweight conv" is exactly the thing we claim to improve on. No paper in this set tests whether shallow high-res ViT features carry enough information. PS3 chose a ConvNeXt lightweight encoder specifically because "The selection score is calculated with low-res features only, making it infeasible to locate fine-grained details" (p5). That sentence supports our motivation.

---

## 3. Foveated Compression (arXiv 2610.07729v2)

### Verbatim quotes

**Abstract (p1), item (h)**
> "We introduce Foveated Compression, which encodes a full-resolution image once and represents it with a mixture of native- and compressed-resolution visual tokens. A behaviorally self-distilled Foveated Merger compresses local visual tokens while preserving compatibility with their native counterparts, and a lightweight Foveated Selector chooses one of nine spatial cells to retain at native resolution using exhaustive budget-matched intervention supervision. Token budgets count visual tokens entering the language model, which govern prefill cost and KV-cache memory; the vision encoder still runs once at full resolution."

> "Within the same 3×3, K=1 action space, a budget-matched region-choice oracle reaches 82.73 macro accuracy versus 69.61 for the learned selector, revealing substantial unrealized headroom. Matched probing further shows that signals predicting when compression breaks the answer are substantially more accessible after language-model computation than to the lightweight prefill-free selector."

**Introduction (p2), the encoder-cost admission**
> "Throughout, token efficiency refers to language-model-side visual tokens: Foveated Compression still runs the vision encoder once at full resolution, so its savings apply to prefill and KV-cache memory rather than to encoder cost."

> "A lightweight Foveated Selector ranks nine equal spatial cells and preserves the highest-scoring cell at native token resolution under a fixed K=1 budget. ... The selector requires neither an additional language-model forward pass nor an additional high-resolution vision-encoder pass, and unselected regions remain represented in compressed form."

**Contributions (p3), item (h)**
> "We introduce Foveated Compression, a mixed-resolution feature-space representation that combines aggressive global compression with native-resolution preservation in one selected region, while requiring only a single full-resolution visual encoding."

> "We introduce a behaviorally self-distilled Foveated Merger that compresses 3 × 3 native visual-token blocks into one token while preserving direct compatibility with native tokens, enabling mixed-resolution replacement within the same encoded image."

> "We formulate fixed-budget spatial fidelity allocation using exhaustive, budget-matched K=1 interventions and tie-aware supervision, enabling controlled comparisons among learned, random, fixed, and oracle region allocation under identical token cost."

**Related work (p3), positioning against trained and frozen**
> "Foveated Compression differs in its representation, supervision, and evaluation setting. We keep the vision-language backbone frozen, in contrast to end-to-end instruction tuning approaches such as FocusLLaVA [41], and train the Foveated Merger to match the frozen full-resolution model's output distribution. ... Unlike image downsampling, feature-space compression also preserves direct access to native tokens from the same full-resolution encoding, allowing selected regions to be restored at native fidelity without re-encoding the image."

> "These approaches demonstrate the value of selectively allocating high-resolution processing, but may require additional region proposal, repeated visual processing, or renewed access to image pixels. ... Foveated Compression instead performs allocation before decoding over a single full-resolution visual encoding: selected native tokens replace their compressed counterparts within the same sequence, while all unselected regions remain represented in compressed form."

**§3.1 (p4)**
> "The vision-language backbone remains frozen throughout training. We first train and freeze the merger, then exhaustively evaluate the nine budget-matched K=1 interventions to supervise the selector."

**§3.2 Merger (p4)**
> "The Foveated Merger operates on the vision-encoder patch grid before Qwen's frozen native visual merger. The encoder produces patch features xi ∈ RC with C=1280. For each 3 × 3 neighborhood, we combine mean pooling with a learned residual transformation: x̃ = (1/9) Σ x_i + W_head φ(W_fc[RMSNorm(x_1); . . . ; RMSNorm(x_9)] + b_fc) + b_head ... We randomly initialize Wfc and zero-initialize the residual head, so the module starts exactly from mean pooling. The merger has 32.77M trainable parameters."

(This is a zero-init residual on the average pool over the final ViT output. It is very close to our own merger design and is the paper's closest overlap with our project.)

**Behavioral self-distillation (p5)**
> "Only the merger is trained; the vision encoder, native visual merger, and language model remain frozen. The native model generates a greedy teacher answer y1:L, and the compressed model is teacher-forced on the same sequence. ... We minimize L_merge = (1/L) Σ D_KL(p_T^(ℓ) ∥ p_S^(ℓ)), thereby distilling the frozen model's full-resolution predictive behavior without ground-truth answer supervision."

**§3.3 Selector (p5), item (b)**
> "Each compressed unit u corresponds to nine native visual tokens. ... We construct a 512-dimensional visual descriptor v_u = P_n(LN(h̄_u)) + P_c(LN(c_u)) + P_d(LN(h̄_u) − LN(c_u)) + P_xy(p_u), where ... The four terms encode native content, compressed content, compression-induced discrepancy, and location."

> "Question tokens are obtained from the frozen language-model embedding table, truncated to 48 tokens, projected to 512 dimensions, and encoded by a lightweight self-attention/FFN block. Each visual descriptor then attends to the question through eight-head cross-attention, with visual units as queries. A depthwise 3 × 3 convolution adds local spatial context, followed by a scoring MLP that predicts one logit ℓu per unit. The selector has 10.8M trainable parameters and requires no additional language-model forward pass. Although the architecture permits question-dependent scoring, Section 4.5 finds no measurable gain attributable to question content alone."

(The features are the final-layer output of the Qwen2.5-VL ViT, in native 14-pixel patch units, plus the question as frozen-LLM token embeddings. It does not use shallow layers.)

**Supervision (p5)**
> "For each training example, we evaluate all nine deterministic K=1 actions using the same generation and scoring protocol as evaluation. If rc is the score obtained by preserving cell c, the winner set is W = {c : rc = maxj rj }. ... We minimize L_selector = − log (Σ_{c∈W} exp(s_c) / Σ_j exp(s_j))."

(The score r_c is the task score. Labels are exhaustive interventions measured against ground truth, not agreement with the full-res model's answer.)

**§3.4 Mixed-resolution construction and positions (p5-6), item (c)**
> "After selection, each compressed unit inside the chosen cell is replaced by its corresponding 3 × 3 block of native visual tokens; all other units remain compressed. Because both representations share the same 3584-dimensional interface, replacement requires neither re-encoding nor an additional projection."

> "Native and compressed tokens share the native visual-grid coordinate system for M-RoPE [31]. Native tokens use unit-stride coordinates, while compressed tokens use the top-left coordinate of their corresponding 3 × 3 native block."

**§4.1 Setup (p6), item (d) resolution**
> "We use Qwen2.5-VL-7B-Instruct as a frozen backbone. The merger is trained on GQA [9], TextVQA [28], DocVQA [21], InfoVQA [22], ChartQA [20], and ScienceQA [19], then frozen before generating exhaustive K=1 selector labels. ... All conditions use geometry-matched preprocessing with image dimensions divisible by 252 pixels."

**Results (p6-7), item (g)**
> "A budget-matched region-choice oracle reaches 82.73 macro accuracy at 20.99% tokens, versus 64.62 for uniform compression and 78.85 for the native reference (Figure 3c). Its 3.87-point advantage over native (95% CI [3.388, 4.366]) reflects a test-time maximum over nine interventions and is interpreted only as an upper bound."

> "The non-deployable K=1 oracle reaches 82.73 at the same 20.99% budget, exceeding the learned selector by 13.12 points (95% CI [12.566, 13.691]). Although it selects using observed test outcomes, the large gap shows that substantially better region choices exist within the same action space."

> "Strong whole-image resizing nevertheless remains better overall. Matched-Budget Downsample reaches 70.99 at 19.82% tokens, outperforming the selector by 1.38 points (95% CI [0.707, 2.062]), while 2× Downsample reaches 72.43 at 24.57%, a 2.82-point advantage (95% CI [2.164, 3.438]). ... Thus, localized fidelity can help when relevant evidence is concentrated, but is not universally preferable."

**Table 1 (p7), macro column** (it reproduces cleanly): Native 78.85; Uniform Foveated Compression (11.11% tokens) 64.62; Iso-Token Downsample 64.86; Random K=1 67.98; Fixed K=1 68.48; Foveated Selector 69.61; Matched-Budget Downsample (19.82%) 70.99; 2x Downsample (24.57%) 72.43; K=1 Region-Choice Oracle 82.73.

**§4.4 Probing: what the selector can see (p7-8)**
> "The raw prefill-free selector signal achieves an AUC of 0.5239 (95% CI [0.4796, 0.5700]), compared with 0.7651 (95% CI [0.7347, 0.7937]) for first-token decoder entropy on the same examples and target. ... Compression-sensitive information is therefore weakly accessible before prefill but substantially more predictable after language-model computation."

**§4.5 Ablation of question content (p8, Table 2)**
> "Question content does not provide a measurable gain: removing it yields 69.80 versus 69.77 for the full selector, with a paired difference of −0.03 points (95% CI [−0.238, 0.180]). Removing both question and explicit spatial inputs yields 69.65, although this also changes model capacity. Together with Section 4.4, these results suggest that the limitation extends beyond question content alone to information accessible before language-model computation."

Table 2 rows: Mean-Pooling Compression 59.05; Behaviorally Trained Merger 64.62 (+5.57); Single-Winner Supervision 68.54; Tie-Aware 69.77; Question Content Removed 69.80; Question and Spatial Inputs Removed 69.65.

**§5 Limitations (p8), item (f), the wall-clock statement**
> "Our token ratios measure visual tokens entering the language model, not end-to-end compute: Foveated Compression runs the full-resolution vision encoder once, whereas pixel-space downsampling also reduces vision-encoder cost. The comparison with downsampling is therefore favorable to the baseline in wall-clock terms, and we do not claim an end-to-end efficiency advantage. We do not report wall-clock or FLOPs measurements, and we do not benchmark against attention-based pruning methods such as FastV [5] and SparseVLM [40] or crop-and-reprocess methods such as V* [34] and ZoomEye [26] under matched token and compute budgets."

> "Moreover, preserving one native-resolution cell cannot recover information lost across the remaining compressed regions."

**Conclusion (p9)**
> "These results suggest that exploiting spatial fidelity allocation will require selection signals that draw on language-model computation, together with stronger compressed representations."

**Appendix A.1 (p13), training details**
> "Main training and full-split evaluation runs were performed on 8× NVIDIA RTX A5000 24GB GPUs. Training the Foveated Merger took approximately 6.9 GPU-hours. Generating exhaustive K=1 selector labels required executing all nine deterministic K=1 actions per training example and took approximately 18.1 GPU-hours in total."

> "Teacher predictions are cached for 79,723 examples using the top-256 output probabilities."

**A.3 (p13)**
> "These ratios measure the number of visual tokens entering the language model. They should not be interpreted as end-to-end compute ratios: Foveated Compression executes the full-resolution vision encoder once, whereas pixel-space downsampling also reduces vision-encoder computation."

### Checklist (Foveated Compression)
- **Reduction inside the ViT:** no. The full encoder runs once at full resolution (p1, p2, p8). The merge is applied to the encoder's final-layer output, before Qwen's own 2x2 merger (p4).
- **Layers:** none; there is no layer ablation.
- **Question-conditioned:** nominally yes (p5), through 8-head cross-attention of the visual units over question tokens taken from the frozen LLM embedding table. It was ablated and gives no measurable gain, -0.03 (p8).
- **Features read by the selector:** final-layer native tokens h_u (9 per unit), the merged token c_u, their difference and position (p5). Deep features at the one resolution that exists. Nothing shallow.
- **Drop, merge or mixed:** the merger takes 3x3 blocks to one token (zero-init residual over average pooling); K=1 of 9 cells is restored to native (p4-6). That is mixed resolution with merge. Positions: compressed tokens use the top-left coordinate of their 3x3 native block under M-RoPE; native tokens use unit-stride coordinates (p6).
- **Input resolution:** images at multiples of 252 px; GQA training cap 600 tokens, others 1,600 (p6, p13). Not high resolution in our sense.
- **Frozen / trained:** Qwen2.5-VL-7B (ViT, merger, LLM) frozen; merger (32.77M) and selector (10.8M) trained (p4-5, p14).
- **Supervision:** the merger uses KL to the frozen full-resolution model's own output distribution with teacher answers, no ground-truth answers (p5). That is label-free self-distillation, like ours. The selector is supervised by exhaustive 9-way interventions scored with the task metric, which uses labels (p5).
- **Measured time:** none. "we do not claim an end-to-end efficiency advantage. We do not report wall-clock or FLOPs measurements" (p8). Only training GPU-hours are reported (p13).

### Judgement (Foveated Compression)
It does a different, weaker part of our method.

**Overlaps**
- Frozen backbone.
- A zero-init residual merger on the average pool.
- Self-distillation from the frozen full-resolution model, without labels.
- Mixed-resolution sequence in a single LLM pass, with merged coarse tokens beside native tokens.
- A text-conditioned selector.
- A K=1-of-9 intervention oracle.

**Does not overlap**
- No saving in the ViT at all. The full encoder runs on the full-resolution image, and the paper itself says it makes no wall-clock claim.
- The selector reads final-layer features, not shallow ones.
- No tokens are removed from ViT layers.
- The selection grid is only 3x3 with K=1.
- The question gave no measurable gain.
- Selector supervision uses labels.
- No timing at all.

**What it tells us**
- Its probing result (AUC 0.52 for the prefill-free selector vs 0.77 for the first-token decoder entropy) is evidence that a selector without LLM computation is weak. This is the strongest published argument against our selector design. We must show our selector does better, or that its failure cost is acceptable.
- The 13-point oracle gap (82.73 vs 69.61) is the number our own oracle-vs-learned analysis will be compared with.
- It also found that plain 2x downsampling (72.43) beats its learned selector. A reviewer will ask us for the same iso-token downsampling baseline measured in wall-clock.
- Its merger design nearly duplicates our B/CA/Attn zero-init pattern. Its combination of that merger with a selector is the nearest published relative of our mixed-resolution output stage.

---

## 4. IPCV (arXiv 2512.18747v1)

### Verbatim quotes

**Abstract (p1), item (h)**
> "Existing token pruning strategies are inadequate: LLM-stage token pruning overlooks the ViT's overhead, while conventional ViT token pruning, without language guidance, risks discarding textually critical visual cues and introduces feature distortions amplified by the ViT's bidirectional attention. To meet these challenges, we propose IPCV, a training-free, information-preserving compression framework for MLLM visual encoders. IPCV enables aggressive token pruning inside the ViT via Neighbor-Guided Reconstruction (NGR) that temporarily reconstructs pruned tokens to participate in attention with minimal overhead, then fully restores them before passing to the LLM."

**Introduction (p1-2)**
> "In practice, as vision encoders increasingly adopt dynamic designs or higher native resolutions, the resulting visual token sequences grow significantly longer, rendering the computational cost of the vision encoder impossible to overlook (as shown in Figure 1)."

> "Absence of language guidance. A fundamental challenge of performing token compression at the vision encoder in MLLMs lies in the absence of language guidance [48]. Since the token compression process occurs before any cross-modal interaction, it risks discarding visual tokens that may appear unimportant from a purely visual perspective but are in fact crucial for downstream language-driven reasoning."

> "Negative influence from pruned tokens. Moreover, the removal of certain vision tokens can introduce feature distortions in the remaining tokens, as the bidirectional attention mechanism in vision transformers [7] propagates information globally."

> "Specifically, in the vision encoder (i.e., ViT), IPCV prunes tokens in shallow layers to reduce the computation costs. Then, in the final layer, we introduce Neighbor-Guided Reconstruction (NGR), which aims to reconstruct the pruned tokens in the following layers based on their most similar remaining tokens (i.e., tokens that are not pruned)."

> "The proposed IPCV is training-free for the ViT and integrates seamlessly into diverse MLLMs. For the LLM stage, IPCV is orthogonal to and compatible with various token compression schemes; in this paper, we pair IPCV by default with the LLM-stage compressor in DART [49] to further reduce redundancy after modal fusion."

**Contributions (p2), item (h)**
> "We provide a systematic comparison of LLM-stage and ViT-stage token pruning in MLLMs, revealing the need and challenges for vision-side token pruning in MLLMs. We propose IPCV, a training-free vision-side token pruning framework that uses Neighbor-Guided Reconstruction (NGR) to deliver a semantically complete vision token set to the LLM, and Attention Stabilization (AS) to mitigate negative influence from pruned tokens."

**Related work (p3), item (c)**
> "Dynamically, tokens are compressed within transformer layers: Token Merging (ToMe) [1] merges redundancy, while pruning within the ViT (DynamicViT [40], EViT [22], SparseViT [4]) removes low-importance tokens and reduces encoder computation. Most methods target single ViTs rather than MLLMs and often require extra training, which is costly in the MLLM setting."

**§3 and §3.1, the layer and the importance score (p3)**
> "In the early ViT layers, redundant tokens are pruned to reduce computation. Their semantic contribution is maintained through Neighbor-Guided Reconstruction, which rectifies the pruned tokens, allowing them to continue contributing in subsequent layers. In this way, the LLM ultimately receives a complete and semantically intact set of vision tokens."

> "Let lp denote the index of the transformer block in the vision encoder where token pruning is applied. ... we compute a token-wise importance score si based on the simple feature-difference criterion: si = ||h_{i,lp} − h_{i,(lp−1)}||_2"

(There is no text input. Importance is the L2 norm of the change between layers l_p-1 and l_p.)

**§3.2 NGR (p4)**
> "We reconstruct each removed token i by adding the average updates of its k neighbors to its original embedding hi, lp : h̃_{i,l} = h_{i,lp} + (1/k) Σ_{j∈N_k(i)} Δh_{j,l}."

**§3.3 Attention Stabilization (p4)**
> "IPCV temporarily retains the pruned tokens as keys and values for a few layers after pruning. Thus, they contribute context in attention while skipping the costly FFN layers [55]."

**§3.4-3.5 (p5), the output is full length, not mixed resolution**
> "The resulting Hfull, lfinal+1 ∈ RL×D matches the original sequence length L prior to pruning. This Reintegration step guarantees that the downstream LLM receives the same number and ordering of visual tokens as in the uncompressed setting, thereby preserving both interface compatibility and semantic integrity without introducing additional computational overhead in earlier layers."

**§4.1 Setup (p5-6), item (f)**
> "We evaluate IPCV primarily on Qwen2-VL-7B-Instruct [45], an instruction-tuned vision–language model, and additionally on InternVL3-38B [62]"

> "For ViT-stage pruning methods, we adopt symmetric settings where both the ViT encoder and LLM decoder retain 50%, 35%, or 20% of tokens. For LLM-stage pruning methods, we use asymmetric settings that retain 100% of ViT tokens while pruning LLM tokens to 20% or 5%."

> "Rel. Latency is total inference time normalized to vanilla (100%), measured on MMBench-EN for image and MVBench for video."

**Table 1 rows (p5)** (Qwen2-VL-7B, MMBench-EN, GQA/MMB/…/OCRBench; Avg. Acc. is relative to vanilla, Rel. Latency in %). The OCRBench column is the dense-text benchmark.

| Setting | Method | OCRBench | Avg. Acc. | Rel. Latency |
|---|---|---|---|---|
| Vanilla | - | 80.3 | 100% | 100% |
| ViT 50% / LLM 50% | IPCV | 76.3 | 97.8% | 70.9% |
| ViT 50% / LLM 50% | ToMe | 39.3 | 86.3% | 71.8% |
| ViT 50% / LLM 50% | ToFu | 76.9 | 92.1% | 75.8% |
| ViT 35% / LLM 35% | IPCV | 70.8 | 94.9% | 60.8% |
| ViT 20% / LLM 20% | IPCV | 23.7 | 81.4% | 51.7% |
| ViT 100% / LLM 20% | FastV | 57.5 | 93.7% | 76.1% |

This table is hard to read exactly: I selected rows and did not reproduce the others. It shows IPCV's OCRBench collapse from 80.3 to 23.7 at 20% tokens.

**§4.2 (p6-7)**
> "In contrast, ViT-stage pruning baselines are prone to removing visual tokens that are critical for grounding textual understanding, resulting in pronounced accuracy degradation. This issue is particularly evident on visual detail-sensitive tasks (OCRBench, VizWiz, TextVQA), where IPCV proves more stable."

**§5.1 Efficiency (p7), item (f)**
> "As shown in Figure 4, ViT-stage pruning achieves larger latency reductions but suffers sharper accuracy degradation, whereas LLM-stage methods plateaus around 69% runtime and fails to deliver additional speedup under higher pruning ratios. ... Compared with LLM-stage pruning, ViT-stage methods such as IPCV retain more LLM tokens and consequently incur larger KV caches, yet this overhead remains acceptable for practical deployment. Moreover, FLOPs alone do not reliably predict latency, methods with similar FLOPs can yield different GPU times."

**Table 4 (p7), MMBench-EN absolute times** (units are min:sec for the whole dataset and TFLOPs per sample as printed). Vanilla 61:12 / prefill 51:18 / 31.9 TFLOPs / 76.6 MB KV / 80.5 acc. IPCV at 50%: 43:25 (70.9%), prefill 33:46, 18.0 TFLOPs, 44.6 MB, 79.7. IPCV at 35%: 37:14 (60.8%), 28:08, 14.1 TFLOPs, 34.9 MB, 77.5. IPCV at 20%: 31:39 (51.7%), 26:42, 10.5 TFLOPs, 25.3 MB, 73.9. FastV (ViT 100% / LLM 20%): 46:33 (76.1%).

**Figure 1 (p1), caption on where time is spent**
> "ViT Encoding versus LLM Prefilling latency proportions across three benchmarks—MMBench (low-resolution images), OCRBench (high-resolution images), and MVBench (videos)—using Qwen2-VL-7B-Instruct and InternVL3-38B." (The bar values are missing in the extraction.)

**§5.3 Ablation (p8, Table 6)**, at ViT 35% / LLM 35%: IPCV 94.9% acc, 60.8% latency; w/o AS 94.1%, 56.1%; w/o Reint. 94.7%, 63.1%; w/o both 93.6%, 60.2%.

**§5.4 Sensitivity to the pruning layer (p8), item (a)**
> "In our default configuration, the pruning start layer is lp = 3, the Attention Stabilization depth is ∆lmax = 7, and the neighbor size in NGR is k = 10. We evaluate IPCV's sensitivity to these hyperparameters on MMBench-EN (see Figure 5). ... For the pruning start layer lp, later pruning is more accurate but less efficient, while earlier pruning is faster with a slight accuracy drop."

(Figure 5 itself is missing from the extraction, so there is no numerical ablation over l_p. This is the only layer-depth statement in the paper.)

**Figure 3 caption (p3)**
> "IPCV prunes redundant visual tokens in the shallow layers of the vision encoder to reduce computation, then reconstructs the pruned tokens at the final layer using Neighbor-Guided Reconstruction (NGR) to deliver a semantically complete token set to the LLM."

**Appendix C (p12), hardware**
> "All experiments are conducted on Nvidia GPUs. Qwen2-VL-7B-Instruct is evaluated on image benchmarks using RTX 4090 (48GB), and on video benchmarks using A100-80G. InternVL3-38B is evaluated on image benchmarks using A100-80G."

**Appendix F (p13)**
> "Without text guidance, our method tends to remove less informative regions, alleviating the impact of pruning on fine-grained content."

(The conclusion on p8 says the same for the method: no language guidance. The text never describes a question-conditioned variant of IPCV.)

### Checklist (IPCV)
- **Reduction inside the ViT:** yes, at layer l_p = 3 (p8). Early or shallow pruning is the default design (p2, p3).
- **Layers:** l_p = 3 default. Attention Stabilization keeps pruned tokens as K/V for Δl_max = 7 layers (p8). A sensitivity study over l_p exists in Fig. 5 but is missing from the text.
- **Question-conditioned:** no. It is explicitly a training-free method with no text guidance (p1, p2, App F p13). The authors name the absence of language guidance as a challenge and do not solve it.
- **Features read:** per-token L2 change between layer l_p-1 and l_p, i.e. shallow features. Token importance does not use any learned module (p3).
- **Drop, merge or mixed:** shallow pruning plus final-layer reconstruction. A pruned token gets its layer-l_p value plus the mean delta of its k=10 nearest retained neighbours (p4). The LLM receives the full original-length sequence (p5). Not mixed resolution: tokens are not merged, and the sequence is restored to full length at the encoder output. LLM-side pruning (DART, FastV) is added separately, so the LLM does not see a mixed-resolution set.
- **Positions:** reconstructed tokens go back to their original positions (Eq. 7, p4); merging of positions is not an issue because nothing is merged.
- **Input resolution:** native resolution of Qwen2-VL, and InternVL3-38B. It includes OCRBench (high-res per its Fig. 1 caption) but the method is not about selecting a high-res subset. All input patches still enter the ViT at layers 0-2.
- **Frozen / trained:** everything frozen; training-free.
- **Supervision:** none.
- **Measured time:** yes, whole-dataset GPU time normalized to vanilla (Tables 1 and 4), on RTX 4090 for images and A100-80G for video (App C). Latency is 70.9% / 60.8% / 51.7% at 50/35/20% retention.

### Judgement (IPCV)
No. It shares our shallow-layer idea with the opposite design.

**Overlaps**
- ViT tokens are pruned at an early layer (l_p = 3) after all patches pass through shallow layers.
- The remaining layers run on fewer tokens.
- Wall-clock is reported.
- Everything is frozen.
- It includes an early-vs-late layer trade-off statement.

**Does not overlap**
- There is no text conditioning. The paper names missing language guidance as a challenge and leaves it unsolved.
- The importance score is a hand-crafted feature-difference norm, so no selector is trained.
- The LLM receives a restored full-length sequence (or a fixed-ratio LLM-side prune), never a mixed-resolution one.
- Nothing is merged to a coarser grid.
- No supervision of any kind.
- It does not work at higher resolution in any special way.

**Why it matters:** it is the best published evidence that early-layer pruning inside the ViT saves real wall-clock time (about 30% at 50% retention, about 40% at 35%). It is also evidence that unguided early pruning breaks dense-text tasks: OCRBench falls from 80.3 to 23.7 at 20% retention. Our question-conditioned selector is the missing piece it identifies in its own introduction. Expect reviewers to ask for IPCV, ToMe and ToFu as training-free baselines at matched token counts.

---

## Cross-paper summary relevant to our claim

| Our feature | QG-VTC | PS3 | Foveated | IPCV |
|---|---|---|---|---|
| Reduction inside ViT | yes, layers 12-22 | no (selection before high-res pass) | no | yes, layer 3 |
| Early/shallow layer | argued against (A1 worst) | n/a | n/a | yes, default l_p=3 |
| Question-conditioned | yes | yes (LLM state) | nominal, no gain | no |
| Selector reads shallow high-res features | no | no (378 + 3-block ConvNeXt) | no (final layer) | no learned selector |
| Merge to coarser grid | soft merge into kept tokens | no, drop | yes (3x3, zero-init) | no |
| Mixed resolution to LLM | no | yes (multi-scale) | yes | no (full length restored) |
| High-res input in scope | no | yes, up to 4K | partly (252-px multiples) | native only |
| Frozen ViT and LLM | partly (LoRA on LLM) | no | yes | yes |
| Label-free self-supervision from full-res run | no | no | merger yes, selector no | no |
| Measured wall-clock | no (TFLOPs) | yes | no (stated) | yes |

No paper has the whole combination: a high-res input with all patches through shallow layers, a trained question-conditioned selector reading shallow high-res features, merge-to-coarse for the rest, remaining ViT layers on the mixed set, a frozen ViT and LLM, label-free supervision from the same model at full resolution, and wall-clock timing. Each paper has one or two of these. The nearest in the pieces we care about are IPCV (early in-ViT pruning plus wall-clock), Foveated Compression (merger, self-distillation, mixed resolution), and PS3 (question-conditioned selection for high-res, with measured ViT-latency gains).

Files read, in /tmp/claude-1000/-home-assanaliabu-vlm-project/cf3e2ca7-5477-4298-9018-ebcf9633c53a/scratchpad/papers_txt/:
- 2504.00654v1.txt
- 2503.19903v2.txt
- 2610.07729v2.txt
- 2512.18747v1.txt

I did not edit any file.