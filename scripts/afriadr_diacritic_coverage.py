"""Share of AfriADR sentences whose reference carries at least one diacritic mark.

Uses the same rule as DER and scripts/mafand_diacritic_coverage.py: a sentence counts as marked
when, after NFD decomposition, it contains at least one combining mark. Letters such as ɛ or ɔ,
which have no decomposition, do not count.

Writes results/afriadr_diacritic_coverage.json. Run from the repo root:
    python scripts/afriadr_diacritic_coverage.py
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from afrinorm.data.afriadr import LANGUAGES, load_split


def has_mark(text: str) -> bool:
    return any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text))


def main() -> None:
    summary = {}
    for lang in LANGUAGES:
        summary[lang] = {}
        for split in ("train", "validation", "test"):
            targets = [ex.target for ex in load_split(lang, split)]
            marked = sum(has_mark(t) for t in targets)
            summary[lang][split] = {"n_sentences": len(targets), "n_with_marks": marked,
                                    "fraction_sentences_with_marks": marked / len(targets) if targets else 0.0}
    out = {"_meta": {"script": "scripts/afriadr_diacritic_coverage.py",
                     "definition": "A sentence is marked when its reference contains at least one "
                                   "combining mark after NFD decomposition, as DER counts marks.",
                     "source": "masakhane/AfriADR via afrinorm.data.afriadr.load_split"},
           "summary": summary}
    path = ROOT / "results" / "afriadr_diacritic_coverage.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for lang, splits in summary.items():
        print(lang, {s: f"{v['fraction_sentences_with_marks']:.4f}" for s, v in splits.items()})


if __name__ == "__main__":
    main()
