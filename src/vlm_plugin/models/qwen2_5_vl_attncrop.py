"""lmms-eval model: Qwen2.5-VL with a low-resolution first look and an attention-guided crop.

Subclass of lmms-eval's own `qwen2_5_vl` wrapper (commit c26b6b2), so prompts, system prompt,
generation settings and answer post-processing are the baseline's. Modes (model_args `mode=`):
  full    the unmodified baseline (delegates to the parent class)
  low     the image at 1/low_factor of the baseline resolution per side (1/4 of the tokens)
  attn    low image -> attention at `layer` picks a window -> [low image, full-res crop, question]
  random  as attn, with a random window of the same shape (control)
Other model_args: layer (e.g. 17 or 17+19), kind (gen | relgen), shape (band | box), frac
(share of the image the crop covers, default 0.25), low_factor (default 2), log_path (JSONL with
the visual-token counts of every request, for the retained-token ratio).
Requests with anything other than exactly one image fall back to the parent class.
Mechanism after ViCrop (arXiv 2502.17422); see src/qwen_attn/core.py.
"""

import json
import os
import sys

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL, _strip_visual_placeholders

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from qwen_attn import core  # noqa: E402


@register_model("qwen2_5_vl_attncrop")
class Qwen2_5_VL_AttnCrop(Qwen2_5_VL):
    def __init__(
        self, mode="attn", layer=None, kind="gen", shape="band", frac=0.25, low_factor=2, log_path=None, **kwargs
    ):
        self.mode = str(mode)
        assert self.mode in ("full", "low", "attn", "random"), self.mode
        super().__init__(**kwargs)  # default attention, exactly as the baseline
        assert self.batch_size_per_gpu == 1, "use --batch_size 1"
        self.layers = [int(x) for x in str(layer).split("+")] if layer is not None else None
        assert self.mode != "attn" or self.layers, "mode=attn needs layer=..."
        self.kind, self.shape, self.frac, self.low_factor = str(kind), str(shape), float(frac), float(low_factor)
        assert self.kind in ("gen", "relgen") and self.shape in ("band", "box")
        self.log_path = log_path
        # our images are already at their final sizes; this processor must not rescale them
        self.proc_free = AutoProcessor.from_pretrained(
            kwargs["pretrained"], min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28
        )
        self.image_token_id = self.proc_free.image_token_id
        # attention weights need eager attention; only the read-out pass uses it (core.eager_llm)
        self._eager = core.eager_llm(self.model) if self.mode == "attn" else None

    def _log(self, rec):
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    @torch.no_grad()
    def _window(self, low_img, text, gh, gw, bh, bw, seed):
        if self.mode == "random":
            return core.random_window(gh, gw, bh, bw, seed)
        inputs = core.build_inputs(self.proc_free, self.system_prompt, [low_img], text, self.model.device)
        core.check_sizes(inputs, [low_img])
        with self._eager:
            out = self.model(**inputs, output_attentions=True, use_cache=False)
        assert out.attentions is not None and out.attentions[0] is not None, "no attention weights returned"
        maps = core.attention_maps(out.attentions, inputs["input_ids"][0], self.image_token_id, gh, gw)
        return core.best_window(maps[self.kind][self.layers].mean(0), bh, bw)

    @torch.no_grad()
    def generate_until(self, requests):
        if self.mode == "full":
            return super().generate_until(requests)
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        for req in requests:
            context, gen_kwargs, doc_to_visual, doc_id, task, split = req.args
            visuals = doc_to_visual(self.task_dict[task][split][doc_id])
            visuals = self.flatten([visuals]) if visuals is not None else []
            if len(visuals) != 1 or not isinstance(visuals[0], Image.Image):
                res.extend(super().generate_until([req]))
                pbar.update(1)
                self._log({"task": task, "doc_id": doc_id, "mode": self.mode, "fallback": True})
                continue
            text = _strip_visual_placeholders(context)
            until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])
            until = [until] if isinstance(until, str) else until
            until = [u for u in until if u != "\n\n"]

            full_img, low_img = core.views(visuals[0], self.image_min_pixels, self.image_max_pixels, self.low_factor)
            gh, gw = low_img.height // core.FACTOR, low_img.width // core.FACTOR
            images, rec = (
                [low_img],
                {
                    "task": task,
                    "doc_id": doc_id,
                    "mode": self.mode,
                    "grid": [gh, gw],
                    "full_tokens": core.n_tokens(full_img),
                    "low_tokens": core.n_tokens(low_img),
                    "crop_tokens": 0,
                },
            )
            if self.mode in ("attn", "random"):
                bh, bw = core.window_shape(gh, gw, self.shape, self.frac)
                r0, c0 = self._window(low_img, text, gh, gw, bh, bw, f"{task}-{doc_id}")
                crop = core.crop_window(full_img, r0, c0, bh, bw, gh, gw)
                images.append(crop)
                rec.update({"window": [r0, c0, bh, bw], "crop_tokens": core.n_tokens(crop)})

            inputs = core.build_inputs(self.proc_free, self.system_prompt, images, text, self.model.device)
            core.check_sizes(inputs, images)
            kw = {"max_new_tokens": 32768, "temperature": 0.0, "top_p": None, "num_beams": 1, **gen_kwargs}
            sample = kw["temperature"] is not None and kw["temperature"] > 0
            cont = self.model.generate(
                **inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=sample,
                temperature=kw["temperature"] if sample else None,
                top_p=kw["top_p"] if sample else None,
                num_beams=kw["num_beams"],
                max_new_tokens=kw["max_new_tokens"],
                use_cache=self.use_cache,
            )
            ans = self.processor.batch_decode(
                [cont[0][inputs.input_ids.shape[1] :]], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            for term in until:
                if len(term) > 0:
                    ans = ans.split(term)[0]
            res.append(ans)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
            self._log(rec)
            pbar.update(1)
        pbar.close()
        return res
