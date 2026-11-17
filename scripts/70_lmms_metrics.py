"""lmms-eval task code for paper P3 (ChartQA test, TextVQA validation, POPE adversarial), copied VERBATIM
from lmms-eval commit c26b6b2713c3ec155962ff990f956bf78e0efe45 (the commit already pinned in scripts/pod_setup_qwen.sh), files
lmms_eval/tasks/<path> below. Function bodies are extracted unchanged with ast.get_source_segment; only the
imports between modules are replaced by this single namespace. sha256 of the upstream files:
  _task_utils/vqa_eval_metric.py: 4e4154c6c7e4657e6c44aa08e184ce5ae0e872665744c6cb684cf645e4647ce0
  _task_utils/yes_no_extract.py: de27c50d64959ca42dd8f6ae46924a32485609402b5dd5b75de47b75e9f2fa83
  chartqa/utils.py: ea4baca21f6ae86a7f56686d42ca2cbdc37e8d06604759c38af898f23240f821
  textvqa/utils.py: 4d1e10d2a72136e2fb11486827f29d955f4782b51e0cafe7228b1d53da14d405
  pope/utils.py: 3b0065321f6d02773df6fca788d786b006a1180a73af350599efeeb75722fe2b
  chartqa/chartqa.yaml: 0e9f4ed9261bdf101b41fb99ea5b147664831bc9b47f8ab2a936b2c74ae15f3b
  textvqa/_default_template_textvqa_yaml: a748d04b76a4956ed453ff32b60695cf5b820fbad0ae64962585355bf225c8e8
  textvqa/textvqa_val.yaml: dd1cc0bf03a20a55d1b5a2cd3ca1942009a13b7ff4b96436d9bee30f8a9a993a
  pope/pope_adv.yaml: 17c8d78dab6f20d879695f7b6862329b8ca15b3f0dc43a0f022d42b4185356c4
Default prompts (lmms_eval_specific_kwargs.default in the yaml files):
  chartqa   pre_prompt "", post_prompt "\nAnswer the question with a single word."
  textvqa   pre_prompt "", post_prompt "\nAnswer the question using a single word or phrase.", ocr false
  pope_adv  pre_prompt "", post_prompt "\nAnswer the question using a single word or phrase."
Datasets (yaml dataset_path / name / split): lmms-lab-encoder/ChartQA test; lmms-lab-encoder/textvqa validation;
lmms-lab-encoder/POPE, name Full, split adversarial.
Wrappers at the end (doc_text, score) call the upstream functions only. `python scripts/70_lmms_metrics.py` runs the
hand-checked cases.
"""
import re
import statistics
from typing import Optional, Tuple

# ---- lmms_eval/tasks/_task_utils/vqa_eval_metric.py (whole module, minus `import re`)
class EvalAIAnswerProcessor:
    """
    Processes an answer similar to Eval AI
        copied from
        https://github.com/facebookresearch/mmf/blob/c46b3b3391275b4181567db80943473a89ab98ab/pythia/tasks/processors.py#L897
    """

    CONTRACTIONS = {
        "aint": "ain't",
        "arent": "aren't",
        "cant": "can't",
        "couldve": "could've",
        "couldnt": "couldn't",
        "couldn'tve": "couldn't've",
        "couldnt've": "couldn't've",
        "didnt": "didn't",
        "doesnt": "doesn't",
        "dont": "don't",
        "hadnt": "hadn't",
        "hadnt've": "hadn't've",
        "hadn'tve": "hadn't've",
        "hasnt": "hasn't",
        "havent": "haven't",
        "hed": "he'd",
        "hed've": "he'd've",
        "he'dve": "he'd've",
        "hes": "he's",
        "howd": "how'd",
        "howll": "how'll",
        "hows": "how's",
        "Id've": "I'd've",
        "I'dve": "I'd've",
        "Im": "I'm",
        "Ive": "I've",
        "isnt": "isn't",
        "itd": "it'd",
        "itd've": "it'd've",
        "it'dve": "it'd've",
        "itll": "it'll",
        "let's": "let's",
        "maam": "ma'am",
        "mightnt": "mightn't",
        "mightnt've": "mightn't've",
        "mightn'tve": "mightn't've",
        "mightve": "might've",
        "mustnt": "mustn't",
        "mustve": "must've",
        "neednt": "needn't",
        "notve": "not've",
        "oclock": "o'clock",
        "oughtnt": "oughtn't",
        "ow's'at": "'ow's'at",
        "'ows'at": "'ow's'at",
        "'ow'sat": "'ow's'at",
        "shant": "shan't",
        "shed've": "she'd've",
        "she'dve": "she'd've",
        "she's": "she's",
        "shouldve": "should've",
        "shouldnt": "shouldn't",
        "shouldnt've": "shouldn't've",
        "shouldn'tve": "shouldn't've",
        "somebody'd": "somebodyd",
        "somebodyd've": "somebody'd've",
        "somebody'dve": "somebody'd've",
        "somebodyll": "somebody'll",
        "somebodys": "somebody's",
        "someoned": "someone'd",
        "someoned've": "someone'd've",
        "someone'dve": "someone'd've",
        "someonell": "someone'll",
        "someones": "someone's",
        "somethingd": "something'd",
        "somethingd've": "something'd've",
        "something'dve": "something'd've",
        "somethingll": "something'll",
        "thats": "that's",
        "thered": "there'd",
        "thered've": "there'd've",
        "there'dve": "there'd've",
        "therere": "there're",
        "theres": "there's",
        "theyd": "they'd",
        "theyd've": "they'd've",
        "they'dve": "they'd've",
        "theyll": "they'll",
        "theyre": "they're",
        "theyve": "they've",
        "twas": "'twas",
        "wasnt": "wasn't",
        "wed've": "we'd've",
        "we'dve": "we'd've",
        "weve": "we've",
        "werent": "weren't",
        "whatll": "what'll",
        "whatre": "what're",
        "whats": "what's",
        "whatve": "what've",
        "whens": "when's",
        "whered": "where'd",
        "wheres": "where's",
        "whereve": "where've",
        "whod": "who'd",
        "whod've": "who'd've",
        "who'dve": "who'd've",
        "wholl": "who'll",
        "whos": "who's",
        "whove": "who've",
        "whyll": "why'll",
        "whyre": "why're",
        "whys": "why's",
        "wont": "won't",
        "wouldve": "would've",
        "wouldnt": "wouldn't",
        "wouldnt've": "wouldn't've",
        "wouldn'tve": "wouldn't've",
        "yall": "y'all",
        "yall'll": "y'all'll",
        "y'allll": "y'all'll",
        "yall'd've": "y'all'd've",
        "y'alld've": "y'all'd've",
        "y'all'dve": "y'all'd've",
        "youd": "you'd",
        "youd've": "you'd've",
        "you'dve": "you'd've",
        "youll": "you'll",
        "youre": "you're",
        "youve": "you've",
    }

    NUMBER_MAP = {
        "none": "0",
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }
    ARTICLES = ["a", "an", "the"]
    PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
    COMMA_STRIP = re.compile(r"(?<=\d)(\,)+(?=\d)")
    PUNCTUATIONS = [
        ";",
        r"/",
        "[",
        "]",
        '"',
        "{",
        "}",
        "(",
        ")",
        "=",
        "+",
        "\\",
        "_",
        "-",
        ">",
        "<",
        "@",
        "`",
        ",",
        "?",
        "!",
    ]

    def __init__(self, *args, **kwargs):
        pass

    def word_tokenize(self, word):
        word = word.lower()
        word = word.replace(",", "").replace("?", "").replace("'s", " 's")
        return word.strip()

    def process_punctuation(self, in_text):
        out_text = in_text
        for p in self.PUNCTUATIONS:
            if (p + " " in in_text or " " + p in in_text) or (re.search(self.COMMA_STRIP, in_text) is not None):
                out_text = out_text.replace(p, "")
            else:
                out_text = out_text.replace(p, " ")
        out_text = self.PERIOD_STRIP.sub("", out_text, re.UNICODE)
        return out_text

    def process_digit_article(self, in_text):
        out_text = []
        temp_text = in_text.lower().split()
        for word in temp_text:
            word = self.NUMBER_MAP.setdefault(word, word)
            if word not in self.ARTICLES:
                out_text.append(word)
            else:
                pass
        for word_id, word in enumerate(out_text):
            if word in self.CONTRACTIONS:
                out_text[word_id] = self.CONTRACTIONS[word]
        out_text = " ".join(out_text)
        return out_text

    def __call__(self, item):
        item = self.word_tokenize(item)
        item = item.replace("\n", " ").replace("\t", " ").strip()
        item = self.process_punctuation(item)
        item = self.process_digit_article(item)
        return item


# ---- lmms_eval/tasks/_task_utils/yes_no_extract.py (whole module after its docstring, minus its imports)
_ANSWERS = ("yes", "no")

# Characters that can open or close a presentation wrapper around the word.
_OPENERS = " \t\r\n*_`#>\"'“‘([{"
_CLOSERS = " \t*_`\"'”’)]}"
# Punctuation that may follow the word in a statement. ``?`` turns it into a question.
_ENDINGS = ".,;:!()[]-—–。，；：！"
_LATEX_OPEN = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|bf)\s*\{")
_WORD = re.compile(r"(yes|no)\b", re.IGNORECASE)
_NUMBER_SIGN = re.compile(r"\.?\s?\d")

_CONTAINER = re.compile(r"<answer\s*>|\\boxed\s*\{", re.IGNORECASE)
_ANSWER_CLOSE = re.compile(r"</answer\s*>", re.IGNORECASE)
_BLANK_LINE = re.compile(r"\n\s*\n")
_BRACE = re.compile(r"[{}]")
_DECLARATION = re.compile(
    r"(?<!\w)(?:(?:the|my|final|correct|short|right)\s+){0,3}answer"
    r"(?:\s+to\s+(?:the|this)\s+question)?[*_]*\s*(?:is\b\s*:?|[:：=])"
    r"|(?<!\w)i(?:\s+will|['’]ll)\s+(?:answer|say|go\s+with)(?!\w)\s*:?",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"(?<!\w)(?:perhaps|maybe|might|possibly|probably|likely|if|whether|unless|suppose|supposing|assume|assuming|could|would|should)(?!\w)",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?\n]")
_STANDALONE_MAX = 80


def _opening_word(text: str) -> Optional[str]:
    """Read yes/no at the start of ``text``.

    Returns the word when it is a statement (followed by the end of the line or
    by punctuation), ``""`` when the text starts with yes/no that is not one
    (``No dog``, ``Yes or no``, ``Yes/No``, ``Yes?``), and ``None`` when the text
    does not start with yes/no.
    """
    text = text.lstrip(_OPENERS)
    latex = _LATEX_OPEN.match(text)
    if latex:
        text = text[latex.end() :].lstrip(_OPENERS)
    word = _WORD.match(text)
    if word is None:
        return None
    rest = text[word.end() : word.end() + 64]
    if rest[:1] in ("/", "-", "'", "’") and rest[1:2].strip():
        return ""  # Yes/No, No-one, no's
    if _NUMBER_SIGN.match(rest):
        return ""  # "No. 12A-G, Jalan ..." abbreviates "number"
    rest = rest.lstrip(_CLOSERS)
    if not rest or rest[0] in "\r\n" or rest[0] in _ENDINGS:
        return word.group(1).lower()
    return ""


def _standalone(line: str) -> Optional[str]:
    """Return yes/no for a line that holds nothing else, else ``None``."""
    if len(line) > _STANDALONE_MAX:
        return None
    core = line.strip(_OPENERS + _CLOSERS + ".!。")
    latex = _LATEX_OPEN.match(core)
    if latex:
        core = core[latex.end() :].strip(_OPENERS + _CLOSERS + ".!。")
    core = core.lower()
    return core if core in _ANSWERS else None


def _declared(block: str, declaration: "re.Match[str]") -> str:
    """Return the answer a declaration names, or ``""`` when it is unusable."""
    word = _opening_word(block[declaration.end() : declaration.end() + 200])
    if not word:
        return ""
    sentence = block[max(0, declaration.start() - 300) : declaration.start()]
    ends = list(_SENTENCE_END.finditer(sentence))
    if ends:
        sentence = sentence[ends[-1].end() :]
    return "" if _HEDGE.search(sentence) else word


def _stated(block: str, opening: bool = False) -> Optional[str]:
    """Return the answer a block states, ``""`` to abstain, ``None`` when it states nothing.

    With ``opening``, the block must open with its statement.
    """
    start = len(block) - len(block.lstrip(_OPENERS))
    if opening:
        first = _DECLARATION.match(block, start)
        lead = _declared(block, first) if first else _opening_word(block)
        if not lead:
            return None
        last = None
        for last in _DECLARATION.finditer(block):
            pass
        if last is not None and last.start() != start and _declared(block, last) != lead:
            return None  # the paragraph goes on to declare something else
        return lead
    last = None
    for last in _DECLARATION.finditer(block):
        pass
    if last is not None:
        return _declared(block, last)
    stated = {_standalone(line) for line in block.splitlines()}
    stated.add(_opening_word(block))
    stated -= {None, ""}
    if len(stated) == 1:
        return stated.pop()
    return "" if stated else None


def _last_container(text: str) -> Optional[Tuple[str, str]]:
    """Return the content of the last ``<answer>``/``\\boxed{}`` container and the text after it, or ``None``."""
    last = None
    for last in _CONTAINER.finditer(text):
        pass
    if last is None:
        return None
    if last.group().startswith("<"):
        close = _ANSWER_CLOSE.search(text, last.end())
        if close is None:
            return text[last.end() :], ""
        return text[last.end() : close.start()], text[close.end() :]
    depth = 1
    for brace in _BRACE.finditer(text, last.end()):
        depth += 1 if brace.group() == "{" else -1
        if depth == 0:
            return text[last.end() : brace.start()], text[brace.end() :]
    return text[last.end() :], ""


def _states_other(text: str, answer: str) -> bool:
    """Whether ``text`` states the other answer: in a declaration, a yes/no line or a paragraph opening."""
    other = "no" if answer == "yes" else "yes"
    if any(_declared(text, declaration) == other for declaration in _DECLARATION.finditer(text)):
        return True
    if any(_standalone(line) == other for line in text.splitlines()):
        return True
    return any(_opening_word(block) == other for block in _BLANK_LINE.split(text))


def _container_answer(content: str) -> str:
    standalone = _standalone(content.strip())
    if standalone:
        return standalone
    content = content.strip()
    declaration = _DECLARATION.match(content, len(content) - len(content.lstrip(_OPENERS)))
    if declaration:
        return _declared(content, declaration)
    return _opening_word(content) or ""


def extract_yes_no_answer(response) -> str:
    """Return the final ``"yes"``/``"no"`` a response states, or ``""`` (see the module docstring)."""
    if not isinstance(response, str) or not response.strip():
        return ""
    text = response.strip()
    container = _last_container(text)
    if container is not None:
        content, after = container
        answer = _container_answer(content)
        # "\boxed{Yes}? ... So the answer is No." -- a later statement of the other answer: not sure.
        return "" if answer and _states_other(after, answer) else answer
    paragraphs = [block for block in _BLANK_LINE.split(text) if block.strip()]
    if len(paragraphs) > 1:
        last = _stated(paragraphs[-1])
        first = _stated(paragraphs[0], opening=True)
        if last == "" or (first and last and first != last):
            return ""
        return last or first or ""
    return _stated(text) or ""


# ---- lmms_eval/tasks/chartqa/utils.py
def chartqa_doc_to_text(doc, lmms_eval_specific_kwargs):
    question = doc["question"]
    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    post_prompt = lmms_eval_specific_kwargs["post_prompt"]
    return f"{pre_prompt}{question}{post_prompt}"


def chartqa_process_results(doc, results):
    pred = results[0]
    question_type = doc["type"]
    score = relaxed_correctness(pred, doc["answer"])
    score = 1.0 if score else 0.0
    return_dict = {"relaxed_overall": score}
    if question_type == "human_test":
        return_dict["relaxed_human_split"] = score
    else:
        return_dict["relaxed_augmented_split"] = score
    return return_dict


def relaxed_correctness(prediction, target, max_relative_change: float = 0.05) -> bool:
    """Calculates relaxed correctness.

    The correctness tolerates certain error ratio defined by max_relative_change.
    See https://arxiv.org/pdf/2203.10244.pdf, end of section 5.1:
    “Following Methani et al. (2020), we use a relaxed accuracy measure for the
    numeric answers to allow a minor inaccuracy that may result from the automatic
    data extraction process. We consider an answer to be correct if it is within
    5% of the gold answer. For non-numeric answers, we still need an exact match
    to consider an answer to be correct.”

    This funcion is taken from https://github.com/QwenLM/Qwen-VL/blob/34b4c0ee7b07726371b960911f249fe61b362ca3/eval_mm/evaluate_vqa.py#L113
    Args:
      target: List of target string.
      prediction: List of predicted string.
      max_relative_change: Maximum relative change.

    Returns:
      Whether the prediction was correct given the specified tolerance.
    """

    def _to_float(text: str):
        try:
            if text.endswith("%"):
                # Convert percentages to floats.
                return float(text.rstrip("%")) / 100.0
            else:
                return float(text)
        except ValueError:
            return None

    prediction_float = _to_float(prediction)
    target_float = _to_float(target)
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    else:
        return prediction.lower() == target.lower()


# ---- lmms_eval/tasks/textvqa/utils.py
def textvqa_process_results(doc, result):
    eval_ai_processor = EvalAIAnswerProcessor()
    assert len(result) == 1, f"The result should be a list of length 1, but got {len(result)}."
    resAns = eval_ai_processor(result[0])
    accuracy = 0

    if "answers" in doc and doc["answers"] is not None:
        gtAcc = []

        for i in range(len(doc["answers"])):
            doc["answers"][i] = eval_ai_processor(doc["answers"][i])

        for i in range(len(doc["answers"])):
            otherGTAns = [doc["answers"][j] for j in range(len(doc["answers"])) if i != j]
            matchingAns = [item for item in otherGTAns if item == resAns]
            acc = min(1, float(len(matchingAns)) / 3)
            gtAcc.append(acc)
        accuracy = statistics.mean(gtAcc)

    return {
        "exact_match": accuracy,
        "submission": {
            "question_id": doc["question_id"],
            "answer": resAns,
        },
    }


def textvqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    pre_prompt = ""
    _post_post = ""
    ocr_ref = ""
    if lmms_eval_specific_kwargs:
        if "pre_prompt" in lmms_eval_specific_kwargs:
            pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
        if "post_prompt" in lmms_eval_specific_kwargs:
            post_prompt = lmms_eval_specific_kwargs["post_prompt"]
        if "ocr" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["ocr"]:
            ocr_ref = f"\nReference OCR token: {', '.join(doc['ocr_tokens'])}"
    return f"{pre_prompt}{doc['question'].capitalize()}{ocr_ref}{post_prompt}"


# ---- lmms_eval/tasks/pope/utils.py
def pope_doc_to_text(doc, lmms_eval_specific_kwargs):
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    # Assuming the 'doc' dictionary has a key 'question' with the question text
    question = doc["question"].strip()
    return f"{pre_prompt}{question}{post_prompt}"


def pope_process_results(doc, results):
    pred = extract_yes_no_answer(results[0]) or results[0].lower().strip()
    gt_ans = doc["answer"].lower().strip()
    assert gt_ans in ["yes", "no"]
    score = 1.0 if pred == gt_ans else 0.0
    return {
        "pope_accuracy": {"question_id": doc["question_id"], "score": score, "prediction": pred, "ground_truth": gt_ans},
        "pope_precision": {"question_id": doc["question_id"], "score": score, "prediction": pred, "ground_truth": gt_ans},
        "pope_recall": {"question_id": doc["question_id"], "score": score, "prediction": pred, "ground_truth": gt_ans},
        "pope_f1_score": {"question_id": doc["question_id"], "score": score, "prediction": pred, "ground_truth": gt_ans},
        "pope_yes_ratio": {"question_id": doc["question_id"], "score": score, "prediction": pred, "ground_truth": gt_ans},
    }


def pope_aggregate_accuracy(results):
    total_score = 0
    for result in results:
        total_score += result["score"]
    avg_score = total_score / len(results)
    return avg_score


def pope_aggregate_precision(results):
    true_positives = 0
    false_positives = 0
    for result in results:
        pred = result["prediction"]
        gt = result["ground_truth"]
        if gt == "yes" and pred == "yes":
            true_positives += 1
        elif gt == "no" and pred == "yes":
            false_positives += 1
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    return precision


def pope_aggregate_recall(results):
    true_positives = 0
    false_negatives = 0
    for result in results:
        pred = result["prediction"]
        gt = result["ground_truth"]
        if gt == "yes" and pred == "yes":
            true_positives += 1
        elif gt == "yes" and pred == "no":
            false_negatives += 1
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    return recall


def pope_aggregate_f1_score(results):
    precision = pope_aggregate_precision(results)
    recall = pope_aggregate_recall(results)
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return f1_score


def pope_aggregate_yes_ratio(results):
    """Return the fraction of model responses that are exactly "yes"."""
    yes_count = 0
    for result in results:
        if result["prediction"] == "yes":
            yes_count += 1
    yes_ratio = yes_count / len(results) if results else 0
    return yes_ratio


# ================================================================== wrappers (ours; they only call the code above)
import copy as _copy

DEFAULT_KWARGS = {
    "ChartQA": {"pre_prompt": "", "post_prompt": "\nAnswer the question with a single word."},
    "TextVQA": {"pre_prompt": "", "post_prompt": "\nAnswer the question using a single word or phrase.", "ocr": False},
    "POPE": {"pre_prompt": "", "post_prompt": "\nAnswer the question using a single word or phrase."},
}


def doc_text(ds, doc):
    """The task's doc_to_text with its default lmms_eval_specific_kwargs (the text of the user turn)."""
    kw = dict(DEFAULT_KWARGS[ds])
    if ds == "ChartQA":
        return chartqa_doc_to_text(doc, kw)
    if ds == "TextVQA":
        return textvqa_doc_to_text(doc, kw)
    return pope_doc_to_text(doc, kw)


def score(ds, doc, pred):
    """Per-question score with the task's process_results; doc fields used: ChartQA answer/type,
    TextVQA answers (copied: upstream normalises doc['answers'] in place), POPE answer/question_id."""
    if ds == "ChartQA":
        r = chartqa_process_results(doc, [pred])
        return {"score": float(r["relaxed_overall"]), "split": "human" if "relaxed_human_split" in r else "augmented"}
    if ds == "TextVQA":
        d = {"answers": list(doc["answers"]), "question_id": doc.get("question_id")}
        r = textvqa_process_results(d, [pred])
        return {"score": float(r["exact_match"]), "processed": r["submission"]["answer"]}
    r = pope_process_results({"answer": doc["answer"], "question_id": doc.get("question_id")}, [pred])["pope_accuracy"]
    return {"score": float(r["score"]), "parsed": r["prediction"], "gt": r["ground_truth"]}


def pope_f1(parsed, gts):
    """pope_aggregate_f1_score / precision / recall / yes_ratio over parsed predictions and ground truths."""
    res = [{"prediction": p, "ground_truth": g, "score": float(p == g)} for p, g in zip(parsed, gts)]
    return {"f1": pope_aggregate_f1_score(res), "precision": pope_aggregate_precision(res), "recall": pope_aggregate_recall(res),
            "yes_ratio": pope_aggregate_yes_ratio(res), "accuracy": pope_aggregate_accuracy(res)}


# Hand-checked cases: expected values worked out by hand from the metric definitions (not by running the code).
CASES = [
    # ChartQA relaxed accuracy: |p - t| / |t| <= 0.05 for numbers (percent sign -> /100), case-insensitive exact match otherwise
    ("ChartQA", {"answer": "12.5", "type": "human_test"}, "12", 1.0),        # 0.5 / 12.5 = 0.04
    ("ChartQA", {"answer": "12.5", "type": "human_test"}, "13.2", 0.0),      # 0.7 / 12.5 = 0.056
    ("ChartQA", {"answer": "0.45", "type": "augmented_test"}, "45%", 1.0),  # 45% -> 0.45
    ("ChartQA", {"answer": "Yes", "type": "augmented_test"}, "yes", 1.0),
    ("ChartQA", {"answer": "blue", "type": "human_test"}, "Blue.", 0.0),    # no punctuation stripping
    ("ChartQA", {"answer": "0", "type": "human_test"}, "0.0", 0.0),         # target 0 is falsy -> string comparison
    ("ChartQA", {"answer": "2018", "type": "human_test"}, "2,018", 0.0),    # float('2,018') fails -> string comparison
    # TextVQA VQA accuracy: mean over the 10 leave-one-out subsets of min(1, #matches / 3), EvalAI normalisation
    ("TextVQA", {"answers": ["nokia"] * 3 + ["nokia phone"] * 7}, "Nokia", 0.9),          # (3 * 2/3 + 7 * 1) / 10
    ("TextVQA", {"answers": ["nokia"] * 3 + ["nokia phone"] * 7}, "the Nokia.", 0.9),     # article and period removed
    ("TextVQA", {"answers": ["2"] * 10}, "two", 1.0),                                      # number words -> digits
    ("TextVQA", {"answers": ["coca cola"] * 2 + ["coke"] * 8}, "coca cola", 0.6),          # (2 * 1/3 + 8 * 2/3) / 10
    ("TextVQA", {"answers": ["stop"] * 1 + ["yield"] * 9}, "stop", 0.3),                   # (1 * 0 + 9 * 1/3) / 10
    # POPE: extract_yes_no_answer, else lower().strip(); exact match with the gold yes / no
    ("POPE", {"answer": "yes", "question_id": 1}, "Yes", 1.0),
    ("POPE", {"answer": "no", "question_id": 2}, "No.", 1.0),
    ("POPE", {"answer": "yes", "question_id": 3}, "Yes, there is a dog.", 1.0),
    ("POPE", {"answer": "no", "question_id": 4}, "There is no dog", 0.0),                 # no statement -> raw string != "no"
    ("POPE", {"answer": "no", "question_id": 5}, "yes", 0.0),
]


def check():
    bad = []
    for ds, doc, pred, want in CASES:
        got = score(ds, doc, pred)["score"]
        if abs(got - want) > 1e-9:
            bad.append((ds, doc, pred, want, got))
    f = pope_f1(["yes", "yes", "no", "no", "yes"], ["yes", "no", "no", "yes", "yes"])   # TP 2, FP 1, FN 1 -> P = R = F1 = 2/3
    if abs(f["f1"] - 2 / 3) > 1e-9 or abs(f["yes_ratio"] - 0.6) > 1e-9 or abs(f["accuracy"] - 0.6) > 1e-9:
        bad.append(("POPE f1", f))
    t = {"ChartQA": doc_text("ChartQA", {"question": "What is the value?"}),
         "TextVQA": doc_text("TextVQA", {"question": "what does UPS say?"}),
         "POPE": doc_text("POPE", {"question": " Is there a dog in the image? "})}
    want_t = {"ChartQA": "What is the value?\nAnswer the question with a single word.",
              "TextVQA": "What does ups say?\nAnswer the question using a single word or phrase.",     # str.capitalize() as upstream
              "POPE": "Is there a dog in the image?\nAnswer the question using a single word or phrase."}
    bad += [("prompt", k, t[k], want_t[k]) for k in t if t[k] != want_t[k]]
    return {"cases": len(CASES) + 1 + len(t), "failed": bad}


if __name__ == "__main__":
    import json
    r = check()
    print(json.dumps(r, indent=1, default=str))
    raise SystemExit(1 if r["failed"] else 0)
