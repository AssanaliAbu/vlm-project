"""Download the public datasets used by the reported runs, or a small sample of each.

The ids, configs and splits below are the ones the experiment scripts pass to `datasets.load_dataset` (source
script in `used_by`). Revisions: the DocVQA / InfographicVQA revision is the one scripts/76 pins (the hub head since
2024-04-18); scripts/40, 58 and 60 stream the hub head without a revision, and scripts/40 reads the same rows under the
alias `lmms-lab-encoder/DocVQA`. The other sets are not pinned here (scripts/70 pins its own ChartQA / TextVQA / POPE
revisions and reads POPE from another configuration; it is not covered by this list). Note: the experiment scripts read every dataset with `streaming=True`, i.e. straight
from the Hugging Face Hub at run time, so they need network access whatever this script did. Use this script to
check access before a paid run, to keep a local copy for offline inspection (`--what ...`, written to the `datasets`
cache under --cache-dir), or to make the small sample dataset (`--sample N`: the first N rows of each set, streamed,
saved as rows.jsonl + PNG images under CACHE_DIR/sample/<key>/).

Model: google/gemma-4-E4B-it (frozen; the pods used snapshot 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c). It is not
downloaded here: transformers fetches it on first use (or `hf download google/gemma-4-E4B-it`). The pods downloaded
it without a token; if the model page asks you to accept the Gemma terms, accept them there and run `hf auth login`.

Usage:
  python3 scripts/download_data.py --list
  python3 scripts/download_data.py --what all [--cache-dir data/hf]
  python3 scripts/download_data.py --what all --sample 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "google/gemma-4-E4B-it"
DOCVQA_REV = "539088ef8a8ada01ac8e2e6d4e372586748a265e"  # pinned in scripts/76 only (40, 58, 60: hub head)


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset split as the experiment scripts load it."""

    key: str
    group: str  # "train" or "eval"
    repo: str
    config: str | None
    split: str
    revision: str | None
    used_by: str


CAULDRON = "HuggingFaceM4/the_cauldron"
SPECS: list[DatasetSpec] = [
    # training mix (35 / 35 / 15 / 15 %) and the zoom calibration questions (infographic_vqa, docvqa)
    DatasetSpec("cauldron_infographic_vqa", "train", CAULDRON, "infographic_vqa", "train", None, "scripts/06, 43, 58"),
    DatasetSpec("cauldron_docvqa", "train", CAULDRON, "docvqa", "train", None, "scripts/06, 43, 58"),
    DatasetSpec("cauldron_chartqa", "train", CAULDRON, "chartqa", "train", None, "scripts/06, 43"),
    DatasetSpec("cauldron_textvqa", "train", CAULDRON, "textvqa", "train", None, "scripts/06, 43"),
    # validation and hidden-test sets (scripts/40 reads the same rows under the alias lmms-lab-encoder/DocVQA)
    DatasetSpec("docvqa_val", "eval", "lmms-lab/DocVQA", "DocVQA", "validation", DOCVQA_REV, "scripts/40, 58, 60"),
    DatasetSpec(
        "infovqa_val", "eval", "lmms-lab/DocVQA", "InfographicVQA", "validation", DOCVQA_REV, "scripts/40, 58, 60"
    ),
    DatasetSpec("docvqa_test", "eval", "lmms-lab/DocVQA", "DocVQA", "test", DOCVQA_REV, "scripts/76"),
    DatasetSpec("infovqa_test", "eval", "lmms-lab/DocVQA", "InfographicVQA", "test", DOCVQA_REV, "scripts/76"),
    # sets never trained on, and the in-family test splits (src/merger/lmms_scoring TRANSFER)
    DatasetSpec("ocrbench", "eval", "echo840/OCRBench", None, "test", None, "scripts/40"),
    DatasetSpec("ai2d", "eval", "lmms-lab-encoder/ai2d", None, "test", None, "scripts/40"),
    DatasetSpec("mmstar", "eval", "Lin-Chen/MMStar", "val", "val", None, "scripts/40"),
    DatasetSpec("pope", "eval", "lmms-lab-encoder/POPE", None, "test", None, "scripts/40"),
    DatasetSpec("chartqa_test", "eval", "lmms-lab-encoder/ChartQA", None, "test", None, "scripts/40"),
    DatasetSpec("textvqa_val", "eval", "lmms-lab-encoder/textvqa", None, "validation", None, "scripts/40"),
]


def select(what: str) -> list[DatasetSpec]:
    """Return the specs of one group ("train", "eval") or of both ("all")."""
    return [s for s in SPECS if what == "all" or s.group == what]


def print_list(specs: list[DatasetSpec]) -> None:
    """Print the dataset table (no network)."""
    print(f"model: {MODEL_ID} (downloaded by transformers on first use)")
    print(f"{'key':26} {'group':5} {'repo':28} {'config':16} {'split':10} {'revision':10} used by")
    for s in specs:
        rev = s.revision[:8] if s.revision else "-"
        print(f"{s.key:26} {s.group:5} {s.repo:28} {s.config or '-':16} {s.split:10} {rev:10} {s.used_by}")


def download_full(spec: DatasetSpec, cache_dir: Path) -> None:
    """Download and prepare one full split into the `datasets` cache under `cache_dir`."""
    from datasets import load_dataset

    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision, cache_dir=str(cache_dir))
    print(f"[{spec.key}] {len(ds)} rows cached under {cache_dir}", flush=True)


def to_jsonable(value: Any, img_dir: Path, stem: str) -> Any:
    """Make one field JSON-serialisable; PIL images are written as PNG files and replaced by their path."""
    from PIL import Image

    if isinstance(value, Image.Image):
        path = img_dir / f"{stem}.png"
        value.convert("RGB").save(path)
        return str(path.relative_to(img_dir.parent))
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, img_dir, f"{stem}_{i}") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {k: to_jsonable(v, img_dir, f"{stem}_{k}") for k, v in value.items()}
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def download_sample(spec: DatasetSpec, n: int, out_root: Path) -> None:
    """Stream the first `n` rows of one split and save them as rows.jsonl + images/ under out_root/<key>/."""
    from datasets import load_dataset

    out = out_root / spec.key
    (out / "images").mkdir(parents=True, exist_ok=True)
    stream = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision, streaming=True)
    count = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for i, row in enumerate(stream.take(n)):
            rec = {k: to_jsonable(v, out / "images", f"{i:05d}_{k}") for k, v in row.items()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    meta = {"repo": spec.repo, "config": spec.config, "split": spec.split, "revision": spec.revision, "rows": count}
    (out / "source.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[{spec.key}] first {count} rows -> {out}", flush=True)


def main() -> int:
    """Parse the command line and list, sample or download the selected datasets."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["train", "eval", "all"], default="all", help="which group of datasets")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/hf"), help="download / sample root (git-ignored)")
    ap.add_argument("--sample", type=int, default=0, metavar="N", help="only the first N rows of each set (streamed)")
    ap.add_argument("--list", action="store_true", help="print the dataset ids and splits and exit (no network)")
    args = ap.parse_args()

    specs = select(args.what)
    if args.list:
        print_list(specs)
        return 0
    failed: list[str] = []
    for spec in specs:
        try:
            if args.sample > 0:
                download_sample(spec, args.sample, args.cache_dir / "sample")
            else:
                download_full(spec, args.cache_dir)
        except Exception as exc:  # keep going: report every set that failed at the end
            print(f"[{spec.key}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            failed.append(spec.key)
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # A streamed dataset can leave a background prefetch thread alive, which makes the interpreter abort at
    # shutdown after all files are written; flush and leave without running the interpreter's finalisers.
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
