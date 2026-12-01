"""Attention-guided crop for Qwen2.5-VL (training-free), shared by the lmms-eval plugin
(src/vlm_plugin/models/qwen2_5_vl_attncrop.py) and the calibration script (scripts/26).

Method, per image-question pair:
  1. low pass: the image at half the baseline resolution per side (1/4 of the visual tokens, as
     the low-resolution baseline of AwaRes, arXiv 2603.16932), with the question; read the LLM
     attention from the last prompt token to the image tokens at one layer;
  2. choose the window of the low-resolution token grid with the most attention (a full-width
     band of rows for documents, or a box);
  3. crop that window from the full-resolution image and give Qwen [low image, crop, question].
The mechanism (the model's own attention picks the region) follows ViCrop (arXiv 2502.17422);
what differs is the cost: the base view is the low-resolution one, so the total visual tokens
stay below the full-resolution baseline.

Image handling mirrors lmms-eval's qwen2_5_vl wrapper (commit c26b6b2): JPEG quality-85 round
trip, then qwen-vl-utils `smart_resize` to [min_pixels, max_pixels] in multiples of 28 px.
One visual token = 28 x 28 px (14 px patches, 2 x 2 merge); tokens are row-major.
"""

import io
import math
import random

import torch
import torch.nn.functional as F
from PIL import Image

FACTOR = 28  # pixels per visual token side


def smart_resize(height, width, factor=FACTOR, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28):
    """Same rule as qwen_vl_utils.vision_process.smart_resize (kept here so the calibration
    script and the plugin do not depend on that package's defaults)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def jpeg_roundtrip(img, quality=85):
    """lmms-eval sends images to qwen-vl-utils as JPEG quality-85 data URLs; do the same."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def views(img, min_pixels, max_pixels, low_factor=2):
    """Returns (full image at the baseline size, low image at 1/low_factor per side)."""
    src = jpeg_roundtrip(img)
    fh, fw = smart_resize(src.height, src.width, min_pixels=min_pixels, max_pixels=max_pixels)
    lh = max(FACTOR, int(round(fh / low_factor / FACTOR)) * FACTOR)
    lw = max(FACTOR, int(round(fw / low_factor / FACTOR)) * FACTOR)
    return src.resize((fw, fh)), src.resize((lw, lh))


def n_tokens(img):
    return (img.height // FACTOR) * (img.width // FACTOR)


def first_image_span(ids, image_token_id):
    pos = (ids == image_token_id).nonzero().flatten()
    assert pos.numel() > 0, "no image tokens in the prompt"
    s = int(pos[0])
    e = s
    while e < ids.numel() and int(ids[e]) == image_token_id:
        e += 1
    return s, e


def attention_maps(attentions, ids, image_token_id, gh, gw):
    """Per-layer attention maps over the FIRST image's token grid, as distributions.
    Returns {"gen": [L, gh, gw] from the last prompt token,
             "relgen": gen divided by the attention of the token right after the image (which has
                       seen the image but not the question), renormalised}."""
    s, e = first_image_span(ids, image_token_id)
    assert e - s == gh * gw, f"image span {e - s} != grid {gh}x{gw}"
    out = {}
    for name, p in (("gen", ids.numel() - 1), ("pre", e)):
        a = torch.stack([x[0, :, p, s:e].float().mean(0) for x in attentions])  # [L, gh*gw]
        out[name] = (a / a.sum(-1, keepdim=True).clamp_min(1e-9)).reshape(len(attentions), gh, gw).cpu()
    rel = out["gen"] / out["pre"].clamp_min(1e-6)
    out["relgen"] = rel / rel.sum((-1, -2), keepdim=True).clamp_min(1e-9)
    return out


def window_shape(gh, gw, shape, frac):
    """Window size on the low grid covering about `frac` of the image. band: full-width rows."""
    if shape == "band":
        return max(1, min(gh, round(frac * gh))), gw
    k = math.sqrt(frac)
    return max(1, min(gh, round(k * gh))), max(1, min(gw, round(k * gw)))


def best_window(score, bh, bw):
    """Top-left (r0, c0) of the bh x bw window with the largest summed score [gh, gw]."""
    sums = F.avg_pool2d(score[None, None].float(), (bh, bw), stride=1)[0, 0]
    idx = int(sums.argmax())
    return idx // sums.shape[1], idx % sums.shape[1]


def random_window(gh, gw, bh, bw, seed):
    rnd = random.Random(seed)
    return rnd.randrange(gh - bh + 1), rnd.randrange(gw - bw + 1)


def crop_window(full_img, r0, c0, bh, bw, gh, gw):
    """Crop the window (low-grid coordinates) from the full-resolution image, snapped to 28 px."""
    fh, fw = full_img.height, full_img.width
    snap = lambda v: int(round(v / FACTOR)) * FACTOR
    y0, y1 = snap(r0 * fh / gh), snap((r0 + bh) * fh / gh)
    x0, x1 = snap(c0 * fw / gw), snap((c0 + bw) * fw / gw)
    y0, x0 = min(max(y0, 0), fh - FACTOR), min(max(x0, 0), fw - FACTOR)
    y1, x1 = min(max(y1, y0 + FACTOR), fh), min(max(x1, x0 + FACTOR), fw)
    return full_img.crop((x0, y0, x1, y1))


def window_from_box(box, gh, gw, bh, bw):
    """Window of size bh x bw centred on a normalised box [x0, y0, x1, y1] (for the oracle)."""
    cy, cx = (box[1] + box[3]) / 2 * gh, (box[0] + box[2]) / 2 * gw
    r0 = min(max(int(round(cy - bh / 2)), 0), gh - bh)
    c0 = min(max(int(round(cx - bw / 2)), 0), gw - bw)
    return r0, c0


def build_inputs(processor, system_prompt, images, text, device):
    """Chat-format inputs with the images first, then the text (lmms-eval's default layout).
    `processor` must not rescale: the images are already at their final sizes."""
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": [{"type": "image"}] * len(images) + [{"type": "text", "text": text}]})
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=list(images), padding=True, return_tensors="pt").to(device)


def check_sizes(inputs, images):
    """The processor must have kept our sizes (it rescales if they fall outside its pixel range)."""
    for thw, im in zip(inputs["image_grid_thw"].tolist(), images):
        assert thw[1] * 14 == im.height and thw[2] * 14 == im.width, f"processor resized {im.size} to grid {thw}"


def vision_tower_sdpa(model):
    """Keep eager attention for the LLM only (we need its attention weights) and switch the
    vision tower back to the default kernel. With eager attention the ViT materialises
    [heads, patches, patches] float32 matrices: 4.3 GB for a 2,040-token image, which ran a
    24 GB card out of memory in the first smoke test (2026-11-13). Returns the number of
    vision attention modules switched."""
    n = 0
    for m in model.modules():
        if m.__class__.__name__.endswith("VisionAttention") and hasattr(m, "config"):
            m.config._attn_implementation = "sdpa"
            n += 1
    return n


class eager_llm:
    """Context manager: eager attention in the LLM only while we read its attention weights.

    The model must be loaded with its default attention. Loading the whole model with
    attn_implementation="eager" changed Qwen2.5-VL-7B's answers: on 240 DocVQA questions with
    identical inputs, ANLS fell from 0.873 to 0.830 (low resolution) and from 0.923 to 0.859
    (full), with truncated answers (gate run of 2026-11-13). So generation always runs with the
    default kernel, exactly like the baseline, and only the read-out pass switches to eager.
    The LLM attention layers and the mask builder read `config._attn_implementation` at call time."""

    def __init__(self, model):
        self.cfgs = []
        seen = set()
        for m in model.modules():
            name = m.__class__.__name__
            c = getattr(m, "config", None)
            if c is None or "Vision" in name or id(c) in seen or not hasattr(c, "_attn_implementation"):
                continue
            if name.endswith("VLAttention") or name.endswith("TextModel"):
                seen.add(id(c))
                self.cfgs.append(c)
        assert self.cfgs, "no LLM attention config found"

    def __enter__(self):
        self.prev = [c._attn_implementation for c in self.cfgs]
        for c in self.cfgs:
            c._attn_implementation = "eager"
        return self

    def __exit__(self, *exc):
        for c, p in zip(self.cfgs, self.prev):
            c._attn_implementation = p
        return False
