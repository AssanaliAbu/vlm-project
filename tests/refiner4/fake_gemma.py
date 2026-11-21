"""CPU stand-in for Gemma 4 E4B, so scripts/89 (both schedules) and the run-4 tools run end-to-end on the laptop
without the model (refiner run 4 tests, 2026-11-21). NOT a model of Gemma: tiny frozen linear maps with the same
interfaces scripts/89 uses (processor call, tokenizer, chat template, vision tower, embed_vision, get_image_features
through the real merger.mixed.Injector, logits_to_keep). Image features come from the pixels, so the teacher (larger
budget, finer grid) differs from the student and the refiners have something to learn.

Usage: python tests/refiner4/fake_gemma.py SCRIPT ARGS...   (installs the fakes, then runs SCRIPT as __main__)
"""
import contextlib, os, runpy, sys, types

import torch
import torch.nn as nn

D_V, D_T, V, IMG_TOK = 768, 16, 64, 5
GRID = {70: 1, 140: 2, 280: 3, 560: 4, 1120: 6}   # tokens per side at each budget (fake)


class FakeBatch(dict):
    def to(self, *a, **k):
        return self


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        ids = [10 + (ord(c) % 50) for c in text.replace("<turn|>", "")] + [2]
        return {"input_ids": ids}


class FakeProcessor:
    image_token_id = IMG_TOK

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        assert enable_thinking is False and tokenize is False
        return "Q:" + "".join(c.get("text", "") for c in msgs[0]["content"])

    def __call__(self, text, images, max_soft_tokens, pooling_kernel_size, return_tensors="pt"):
        assert pooling_kernel_size == 3 and max_soft_tokens in GRID
        g = GRID[max_soft_tokens]
        img = images[0][0].resize((3 * g * 4, 3 * g * 4))
        x = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(3 * g * 4, 3 * g * 4, 3) / 255.0
        # patches of 4x4 px -> [3g, 3g, 48], row-major
        p = x.reshape(3 * g, 4, 3 * g, 4, 3).permute(0, 2, 1, 3, 4).reshape(9 * g * g, 48)
        ys, xs = torch.meshgrid(torch.arange(3 * g), torch.arange(3 * g), indexing="ij")
        pos = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
        t = [10 + (ord(c) % 50) for c in text[0][:20]]
        ids = torch.tensor([[1] + [IMG_TOK] * (g * g) + t])
        return FakeBatch(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=p[None], image_position_ids=pos[None])


class FakeVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(48, D_V, bias=False)

    def forward(self, pixel_values, pixel_position_ids):
        n = pixel_values.shape[1]; g3 = int(round(n ** 0.5)); g = g3 // 3
        h = self.lin(pixel_values[0]).reshape(g, 3, g, 3, D_V).mean((1, 3)).reshape(1, g * g, D_V) * D_V ** 0.5
        return types.SimpleNamespace(last_hidden_state=h)


class FakeEmbedVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D_V, D_T, bias=False)

    def forward(self, inputs_embeds):
        x = inputs_embeds.float()
        return self.lin(x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt())


class FakeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower, self.embed_vision = FakeVision(), FakeEmbedVision()
        self.language_model = nn.Module()
        self.emb = nn.Embedding(V, D_T)

    def get_image_features(self, pixel_values, image_position_ids=None, **kw):
        T = self.vision_tower(pixel_values, image_position_ids).last_hidden_state
        return types.SimpleNamespace(pooler_output=[self.embed_vision(inputs_embeds=T)[0]])


class FakeGemma(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1234)
        self.model = FakeCore()
        self.head = nn.Linear(D_T, V, bias=False)

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_position_ids=None, mm_token_type_ids=None, logits_to_keep=1):
        B, n = input_ids.shape
        h = self.model.emb(input_ids)
        feats = self.model.get_image_features(pixel_values, image_position_ids).pooler_output
        f = torch.cat(list(feats), 0)
        m = input_ids == IMG_TOK
        k = int(m.sum())
        if f.shape[0] != k:   # stock path with several identical rows (not used by scripts/89)
            f = f.repeat(k // f.shape[0], 1)
        h = h.clone(); h[m] = f.to(h.dtype)
        c = h.cumsum(1) / torch.arange(1, n + 1, dtype=h.dtype)[None, :, None]
        return types.SimpleNamespace(logits=self.head(torch.tanh(c))[:, -logits_to_keep:])


class FakeSuffix:
    def __init__(self, lm):
        pass

    def __call__(self, n):
        return contextlib.nullcontext()


def install():
    import transformers
    transformers.AutoProcessor = FakeProcessor
    transformers.Gemma4ForConditionalGeneration = FakeGemma
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    import merger.run2 as r2
    r2.SuffixLayers = FakeSuffix
    if "datasets" not in sys.modules:
        try:
            import datasets  # noqa: F401
        except ImportError:
            sys.modules["datasets"] = types.SimpleNamespace(__version__="fake")
    mg = types.ModuleType("transformers.models.gemma4.modeling_gemma4"); mg.__file__ = os.path.abspath(__file__)
    sys.modules["transformers.models.gemma4.modeling_gemma4"] = mg   # the real one imports scipy (broken on the laptop)
    nn.Module.cuda = lambda self, *a, **k: self
    _to = torch.Tensor.to

    def to(self, *a, **k):
        if a and isinstance(a[0], str) and a[0].startswith("cuda"): a = ("cpu",) + a[1:]
        if isinstance(k.get("device"), str) and k["device"].startswith("cuda"): k["device"] = "cpu"
        return _to(self, *a, **k)
    torch.Tensor.to = to
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.get_device_name = lambda *a, **k: "cpu (fake Gemma)"


if __name__ == "__main__":
    install()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
