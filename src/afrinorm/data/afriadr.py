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
import unicodedata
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


def normalize_unicode(text: str) -> str:
    """Canonicalize to NFC. AfriADR's raw TSV rows are not guaranteed to use a
    consistent Unicode normalization form -- the same visual character can be
    stored as a single precomposed codepoint (NFC) or as a base character plus
    a separate combining mark (NFD) depending on the row, which would otherwise
    train a byte-level model on two different byte sequences for what should
    be identical text. This was always a stated hard constraint (see
    docs/design.html Section 4.2, "Unicode normalization first") but was never
    actually implemented until now (project audit, finding M4).

    NFC is the form chosen for storage/training. `afrinorm.eval.metrics` does
    its own NFD decomposition internally for scoring regardless of the input's
    form, so this choice doesn't affect metric correctness -- only training
    and byte-sequence consistency.
    """
    return unicodedata.normalize("NFC", text)


def load_split(lang: str, split: str) -> list[AfriADRExample]:
    """Load one language/split as a list of (text, target) examples, both
    columns normalized to NFC (see normalize_unicode)."""
    path = download_split(lang, split)
    examples = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            examples.append(
                AfriADRExample(
                    text=normalize_unicode(row["text"]),
                    target=normalize_unicode(row["target"]),
                )
            )
    return examples
