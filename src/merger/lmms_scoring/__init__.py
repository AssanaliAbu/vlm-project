"""Prompts and answer parsing of lmms-eval (commit c26b6b2713c3ec155962ff990f956bf78e0efe45, the
commit used for the Qwen comparison on 2026-11-13), re-implemented for our own generation loop.

The three parsers lmms-eval imports from `tasks/_task_utils` are vendored verbatim
(`mcq_extract.py`, `yes_no_extract.py`, `vqa_eval_metric.py`). The per-task logic below follows the
task files at that commit (read 2026-11-16):
  ocrbench/utils.py         prompt = question.strip(); score = 1 if a gold answer is a substring of the
                            prediction (lower-cased, full-width ASCII folded; HME100k: spaces removed)
  ai2d/ai2d.yaml, utils.py  "{question}\n{A. opt ...}\nAnswer with the option's letter from the given
                            choices directly."; filter ^\s*([A-Z])\. ; exact match, case and punctuation ignored
  mmstar/                   question.strip() + "\nAnswer with the option's letter from the given choices
                            directly"; extract_mcq_answer(pred, ABCD) == gold letter
  pope/                     question.strip() + "\nAnswer the question using a single word or phrase.";
                            pred = extract_yes_no_answer(pred) or pred.lower().strip(); accuracy, F1 on "yes"
  chartqa/                  question + "\nAnswer the question with a single word."; relaxed accuracy (5%)
  textvqa/                  question.capitalize() + "\nAnswer the question using a single word or phrase.";
                            EvalAI answer processing, VQA accuracy min(1, matches / 3) over leave-one-out sets
Datasets: the lmms-lab sets were renamed to lmms-lab-encoder/* on the Hub (lmms-lab/* now redirects there,
checked 2026-11-16); the commit's task files use the lmms-lab-encoder names, so we do too.
max_new_tokens: as in the task files (OCRBench 128, AI2D 16, POPE 128, ChartQA 16); MMStar and
TextVQA set none (lmms-eval's model default), we use 32 for both.
"""
import statistics
import string

from .mcq_extract import extract_mcq_answer
from .vqa_eval_metric import EvalAIAnswerProcessor
from .yes_no_extract import extract_yes_no_answer

_EVALAI = EvalAIAnswerProcessor()


def _fold_fullwidth_ascii(text):
    out = []
    for ch in text:
        c = ord(ch)
        out.append(chr(c - 0xFEE0) if 0xFF01 <= c <= 0xFF5E else " " if c == 0x3000 else ch)
    return "".join(out)


# ---- OCRBench (v1) ----
def ocrbench_text(ex):
    return ex["question"].strip()


def ocrbench_score(pred, ex):
    pred, gold = pred.strip(), ex["answer"]
    golds = gold if isinstance(gold, list) else [gold]
    if ex["dataset"] == "HME100k":
        p = pred.strip().replace("\n", " ").replace(" ", "")
        return float(any(g.strip().replace("\n", " ").replace(" ", "") in p for g in golds))
    p = _fold_fullwidth_ascii(pred).lower().strip().replace("\n", " ")
    return float(any(_fold_fullwidth_ascii(g).lower().strip().replace("\n", " ") in p for g in golds))


# ---- AI2D ----
def ai2d_text(ex):
    choices = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(ex["options"]))
    return f"{ex['question']}\n{choices}\nAnswer with the option's letter from the given choices directly."


def _exact_match_ci_np(pred, gold):
    tbl = str.maketrans("", "", string.punctuation)
    return float(pred.lower().translate(tbl) == gold.lower().translate(tbl))


def ai2d_score(pred, ex):
    import re
    m = re.compile(r"^\s*([A-Z])\.").match(pred)
    filt = m.group(1) if m else pred
    return _exact_match_ci_np(filt, chr(ord("A") + int(ex["answer"])))


# ---- MMStar ----
def mmstar_text(ex):
    q = ex["question"].strip().replace(" Please answer yes or no.", "")
    return f"{q}\nAnswer with the option's letter from the given choices directly"


def mmstar_score(pred, ex):
    return float(extract_mcq_answer(pred, choices=["A", "B", "C", "D"]) == ex["answer"].strip().upper())


# ---- POPE ----
def pope_text(ex):
    return ex["question"].strip() + "\nAnswer the question using a single word or phrase."


def pope_label(pred):
    return extract_yes_no_answer(pred) or pred.lower().strip()


def pope_score(pred, ex):
    gold = ex["answer"].lower().strip()
    assert gold in ("yes", "no")
    return float(pope_label(pred) == gold)


def pope_f1(labels, golds):
    tp = sum(p == "yes" and g == "yes" for p, g in zip(labels, golds))
    fp = sum(p == "yes" and g == "no" for p, g in zip(labels, golds))
    fn = sum(p == "no" and g == "yes" for p, g in zip(labels, golds))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


# ---- ChartQA ----
def chartqa_text(ex):
    return f"{ex['question']}\nAnswer the question with a single word."


def relaxed_correctness(prediction, target, max_relative_change=0.05):
    def _to_float(text):
        try:
            return float(text.rstrip("%")) / 100.0 if text.endswith("%") else float(text)
        except ValueError:
            return None
    pf, tf = _to_float(prediction), _to_float(target)
    if pf is not None and tf:
        return abs(pf - tf) / abs(tf) <= max_relative_change
    return prediction.lower() == target.lower()


def chartqa_score(pred, ex):
    return float(relaxed_correctness(pred, ex["answer"]))


# ---- TextVQA ----
def textvqa_text(ex):
    return f"{ex['question'].capitalize()}\nAnswer the question using a single word or phrase."


def textvqa_score(pred, ex):
    res = _EVALAI(pred)
    golds = [_EVALAI(a) for a in ex["answers"]]
    accs = [min(1.0, sum(g == res for j, g in enumerate(golds) if j != i) / 3) for i in range(len(golds))]
    return statistics.mean(accs)


# name -> (HF path, config, split, stride, max questions, max_new_tokens, prompt, scorer, id field or None)
TRANSFER = {
    "OCRBench": ("echo840/OCRBench", None, "test", 1, 2000, 128, ocrbench_text, ocrbench_score, None),
    "AI2D": ("lmms-lab-encoder/ai2d", None, "test", 2, 2000, 16, ai2d_text, ai2d_score, None),
    "MMStar": ("Lin-Chen/MMStar", "val", "val", 1, 2000, 32, mmstar_text, mmstar_score, "index"),
    "POPE": ("lmms-lab-encoder/POPE", None, "test", 5, 2000, 128, pope_text, pope_score, "question_id"),
    "ChartQA": ("lmms-lab-encoder/ChartQA", None, "test", 2, 2000, 16, chartqa_text, chartqa_score, None),
    "TextVQA": ("lmms-lab-encoder/textvqa", None, "validation", 3, 2000, 32, textvqa_text, textvqa_score, "question_id"),
}
FAMILY = {"OCRBench": "unseen", "AI2D": "unseen", "MMStar": "unseen", "POPE": "unseen",
          "ChartQA": "in-family", "TextVQA": "in-family"}
