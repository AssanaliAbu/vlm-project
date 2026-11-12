"""Helpers for mixed coarse/fine token experiments on frozen Gemma 4 (adaptive tokenization).

Shared by scripts/20_attention_selector.py and later scripts. The same logic first appeared
inline in scripts/18_mixed_token_oracle.py (commit d417b84), which is left untouched because
logged results depend on it; the self-tests there verified the injection and sparse-encoding
paths (notes/results_log.md, 2026-11-12).

Geometry: with max_soft_tokens=140 the processor at pooling_kernel_size=3 gives the coarse
(Stock-140) token grid w x h; at pooling_kernel_size=6 it gives the high-res patch grid whose
3x3-pooled tokens form exactly a 2w x 2h grid. One coarse cell = 4 fine tokens = 6x6 patches.
"""
import random
import types

import torch
import torch.nn.functional as F

SUFFIX = "\nAnswer the question using a single word or phrase."


class Injector:
    """Lets us feed our own image tokens: while `feats` is set, `get_image_features` returns it."""

    def __init__(self, model):
        self.core = model.model
        self.feats = None
        self._orig = self.core.get_image_features
        self.core.get_image_features = self._gif

    def _gif(self, pixel_values, image_position_ids=None, **kw):
        if self.feats is None:
            return self._orig(pixel_values, image_position_ids, **kw)
        return types.SimpleNamespace(pooler_output=self.feats)  # list of [n_i, 2560]

    def project(self, token_sets):
        """[n_i, 768] pooled tokens -> the list of LLM-space features to inject."""
        return [self.core.embed_vision(inputs_embeds=t) for t in token_sets]


def prompt_for(proc, question, layout):
    """layout: sequence of "image" / "text", e.g. ("image", "text", "image")."""
    content = [{"type": "image"} if p == "image" else {"type": "text", "text": question + SUFFIX} for p in layout]
    return proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=False)


def batch(proc, question, images, layout, dev="cuda"):
    """Stock-140 processing of every image (rule 6: both kwargs explicit on every call)."""
    return proc(text=[prompt_for(proc, question, layout)], images=[images], max_soft_tokens=140,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


def image_runs(ids, img_tok):
    is_img, runs, i = (ids == img_tok).tolist(), [], 0
    while i < len(is_img):
        if is_img[i]:
            j = i
            while j < len(is_img) and is_img[j]: j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    return runs


def with_spans(b, sizes, img_tok):
    """Text inputs with the i-th run of image tokens resized to sizes[i]."""
    runs = image_runs(b["input_ids"][0], img_tok)
    assert len(runs) == len(sizes), f"{len(runs)} image spans in the prompt, {len(sizes)} expected"
    out = {}
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key not in b: continue
        t, parts, last = b[key][0], [], 0
        for (s, e), n in zip(runs, sizes):
            parts += [t[last:s], t[s:s + 1].repeat(n)]; last = e
        out[key] = torch.cat(parts + [t[last:]])[None]
    return out


@torch.no_grad()
def encode(vt, pv, pos):
    """Stock vision path: full ViT pass + 3x3 pooling. Returns [N, 768] tokens, row-major."""
    return vt(pixel_values=pv, pixel_position_ids=pos).last_hidden_state


@torch.no_grad()
def encode_sparse(vt, pv, pos, fine_list, w_patches):
    """ViT pass over ONLY the 3x3 patch windows of the listed fine tokens [(fy, fx)], then the
    stock pooler's average and sqrt(768) scale. Returns [len(fine_list), 768]."""
    idx = torch.tensor([(3 * fy + dy) * w_patches + (3 * fx + dx)
                        for fy, fx in fine_list for dy in range(3) for dx in range(3)], device=pv.device)
    pv_s, pos_s = pv[:, idx], pos[:, idx]
    pad = torch.zeros(1, idx.numel(), dtype=torch.bool, device=pv.device)
    emb = vt.patch_embedder(pv_s, pos_s, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos_s).last_hidden_state
    out = hs[0].float().reshape(len(fine_list), 9, -1).mean(1) * vt.pooler.root_hidden_size
    return out.to(emb.dtype)


def cells_from_boxes(boxes, w, h):
    m = torch.zeros(h, w, dtype=torch.bool)
    for x0, y0, x1, y1 in boxes:
        cx0, cx1 = min(int(x0 * w), w - 1), min(int(max(x1 * w - 1e-6, 0)), w - 1)
        cy0, cy1 = min(int(y0 * h), h - 1), min(int(max(y1 * h - 1e-6, 0)), h - 1)
        m[cy0:cy1 + 1, cx0:cx1 + 1] = True
    return m


def dilate(m):
    return F.max_pool2d(m[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0


def rows_of(m):
    """Row indicator [h] of the oracle band: the answer cells' rows +/- 1 (as in G1)."""
    return dilate(m).any(1)


def fine_list_rows(rows, w):
    """Fine-token coordinates of whole coarse rows (bool [h] or list of row indices), raster order."""
    idx = rows.nonzero().flatten().tolist() if torch.is_tensor(rows) else sorted(rows)
    return [(2 * cy + dy, fx) for cy in idx for dy in (0, 1) for fx in range(2 * w)]


def shifted_rows(rows, seed):
    """Same band shape at a wrong vertical position, least overlap, seeded."""
    h = rows.numel()
    ys = rows.nonzero().flatten()
    cands = []
    for dy in range(-int(ys.min()), h - int(ys.max())):
        if dy == 0: continue
        s = torch.zeros_like(rows); s[ys + dy] = True
        cands.append((int((s & rows).sum()), dy))
    if not cands: return rows.clone()
    best = min(c[0] for c in cands)
    _, dy = random.Random(seed).choice([c for c in cands if c[0] == best])
    s = torch.zeros_like(rows); s[ys + dy] = True
    return s


def auroc(score, mask):
    s, y = score.float().cpu().reshape(-1), mask.reshape(-1).cpu()
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return None
    return float((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean())


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):  # identical to the earlier eval scripts
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.strip().lower().split())
        if not g and not p: return 1.0
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


@torch.no_grad()
def row_attention(model, inj, b1, b_after, C, w, h, img_tok):
    """LLM attention to the coarse image tokens, summed per page row, one distribution per layer.

    Same computation as in scripts/20_attention_selector.py (commit 6404bba). Returns
    ({"raw", "rel", "gen": [L, h]}, text inputs of the one-image prompt, q_end).
    raw: attention of the last token shared with the prompt that has a second image appended
         after the question (so it is valid in a streaming pass);
    rel: raw divided by the attention of the token right after the image (seen the page, not the
         question), renormalised: a free version of ViCrop's relative attention;
    gen: attention of the last prompt token (not streaming-valid; information only).
    The model must be loaded with attn_implementation="eager".
    """
    ti = with_spans(b1, [w * h], img_tok)
    ids = ti["input_ids"][0]
    s, e = image_runs(ids, img_tok)[0]
    ids2 = with_spans(b_after, [w * h, 4], img_tok)["input_ids"][0]
    n = min(ids.numel(), ids2.numel())
    diff = (ids[:n] != ids2[:n]).nonzero().flatten()
    q_end, gen = (int(diff[0]) if diff.numel() else n) - 1, ids.numel() - 1
    assert q_end >= e + 3, "shared prefix does not cover the question"
    inj.feats = inj.project([C])
    try:
        out = model(**ti, pixel_values=b1["pixel_values"], image_position_ids=b1["image_position_ids"],
                    output_attentions=True)
    finally:
        inj.feats = None
    att = out.attentions
    assert att is not None and att[0].shape[-1] == ids.numel(), "LLM attentions not returned"
    res = []
    for p in (q_end, gen, e):
        a = torch.stack([x[0, :, p, s:e].float().mean(0) for x in att])
        r = a.reshape(len(att), h, w).sum(-1)
        res.append((r / r.sum(-1, keepdim=True).clamp_min(1e-9)).cpu())
    rel = res[0] / res[2].clamp_min(1e-6)
    rel = rel / rel.sum(-1, keepdim=True).clamp_min(1e-9)
    relgen = res[1] / res[2].clamp_min(1e-6)
    relgen = relgen / relgen.sum(-1, keepdim=True).clamp_min(1e-9)
    return {"raw": res[0], "rel": rel, "gen": res[1], "relgen": relgen, "pre": res[2]}, ti, q_end


def select_rows(score, how):
    """Rows to sharpen from a row score [h]. how: "band3", "top3", "mass50", or "topN" / "bandN"."""
    h = score.numel()
    order = score.argsort(descending=True).tolist()
    if how == "mass50":
        cum, rows = 0.0, []
        for r in order[:5]:
            rows.append(r); cum += float(score[r])
            if cum >= 0.5: break
        return sorted(rows)
    k = min(int(how[4:] if how.startswith("band") else how[3:]), h)
    if how.startswith("band"):
        start = int(torch.stack([score[i:i + k].sum() for i in range(h - k + 1)]).argmax())
        return list(range(start, start + k))
    return sorted(order[:k])
