"""Loader for the masakhane/AfriADR benchmark (HuggingFace Hub).

Confirmed by direct inspection (Phase 0, see docs/design.html Section 7 and
VALIDATION.md) rather than assumed from the paper description:

- 5 languages, by ISO code: bbj (Ghomálá'), fon (Fon), ibo (Igbo), wol (Wolof),
  yor (Yorùbá).
- Each language has diacritics/{train,validation,test}/{code}.tsv, two columns:
  "text" (undiacritized source) and "target" (fully diacritized reference).
- There is also a top-level diacritics/{code}.tsv per language -- this is NOT a
  combined train+val+test file, it is a duplicate of the test split (verified:
  identical row count). Ignore it; use the split-specific files.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "masakhane/AfriADR"
LANGUAGES = ("bbj", "fon", "ibo", "wol", "yor")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class AfriADRExample:
    text: str  # undiacritized source
    target: str  # fully diacritized reference


def download_split(lang: str, split: str) -> Path:
    """Download (or reuse the local HF cache for) one language/split TSV file."""
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown AfriADR language {lang!r}; must be one of {LANGUAGES}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; must be one of {SPLITS}")
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"diacritics/{split}/{lang}.tsv",
        repo_type="dataset",
    )
    return Path(path)


def load_split(lang: str, split: str) -> list[AfriADRExample]:
    """Load one language/split as a list of (text, target) examples."""
    path = download_split(lang, split)
    examples = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            examples.append(AfriADRExample(text=row["text"], target=row["target"]))
    return examples
