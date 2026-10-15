"""Diacritic coverage of the MAFAND-MT language-extension data (Section 5.4, Figure 5).

Counts, per language and split, how many target sentences and letters carry a
diacritic mark as the evaluation harness defines one: a combining mark attached
to a base letter (`afrinorm.eval.metrics._to_letter_units`). Letters such as
``ɛ``, ``ɔ``, ``ɲ`` and ``ŋ`` are base letters in their own right, so they are
listed separately and never counted as marks.

Written to explain why Bambara's DER in `results/train_ext.json` is exactly 0.0:
its test split has no marked letters, so DER has an empty denominator and the
harness reports 0.0 by convention. That file's
`fraction_test_examples_with_zero_diacritics` field measures something else
(the fraction of test sentences whose stripped input equals the reference),
which for Bambara differs from the reference only through whitespace; the
`n_sentences_differing_only_in_whitespace` count below shows this directly.

Run from the repo root with the project venv active:
    python scripts/mafand_diacritic_coverage.py
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from afrinorm.data.mafand_mt import LANGUAGE_PAIRS, REPO_URL, load_split
from afrinorm.eval.metrics import _to_letter_units

SPLITS = ("train", "test")
OUTPUT_PATH = Path(__file__).parent.parent / "results" / "mafand_diacritic_coverage.json"


def split_coverage(targets: list[str], inputs: list[str]) -> dict:
    """Coverage counts for one split's (diacritized target, stripped input) pairs."""
    marks: Counter[str] = Counter()
    non_ascii_bases: Counter[str] = Counter()
    other_whitespace: Counter[str] = Counter()
    n_with_marks = 0
    n_marked_letters = 0
    n_differing = 0
    n_whitespace_only = 0
    for target, text in zip(targets, inputs, strict=True):
        units = _to_letter_units(target)
        marked = [u for u in units if u.has_diacritic]
        n_marked_letters += len(marked)
        if marked:
            n_with_marks += 1
        marks.update(m for u in marked for m in u.diacritics)
        non_ascii_bases.update(
            u.base for u in units if u.base.isalpha() and not u.base.isascii()
        )
        other_whitespace.update(ch for ch in target if ch.isspace() and ch != " ")
        if text != target:
            n_differing += 1
            if "".join(" " if ch.isspace() else ch for ch in target) == text:
                n_whitespace_only += 1
    n = len(targets)
    return {
        "n_sentences": n,
        "n_sentences_with_marks": n_with_marks,
        "fraction_sentences_with_marks": n_with_marks / n if n else 0.0,
        "n_marked_letters": n_marked_letters,
        "marks": {unicodedata.name(m): c for m, c in marks.most_common()},
        "n_sentences_input_differs_from_target": n_differing,
        "n_sentences_differing_only_in_whitespace": n_whitespace_only,
        "non_space_whitespace": {f"U+{ord(ch):04X}": c for ch, c in other_whitespace.most_common()},
        "non_ascii_base_letters": dict(non_ascii_bases.most_common()),
    }


def main() -> None:
    summary: dict[str, dict] = {}
    for lang in LANGUAGE_PAIRS:
        summary[lang] = {}
        for split in SPLITS:
            examples = load_split(lang, split)
            summary[lang][split] = split_coverage(
                [ex.target for ex in examples], [ex.text for ex in examples]
            )
            stats = summary[lang][split]
            print(
                f"{lang} {split}: {stats['n_sentences_with_marks']}/{stats['n_sentences']} "
                f"sentences with marks, {stats['n_marked_letters']} marked letters"
            )

    result = {
        "_meta": {
            "script": "scripts/mafand_diacritic_coverage.py",
            "source": f"{REPO_URL}/<pair>/<split>.json, loaded via afrinorm.data.mafand_mt.load_split",
            "definition": (
                "A marked letter is a letter unit carrying at least one combining mark after NFD "
                "decomposition, exactly as DER counts it. Precomposed letters with no "
                "decomposition (e.g. ɛ, ɔ, ɲ, ŋ) are base letters, listed under "
                "non_ascii_base_letters."
            ),
        },
        "summary": summary,
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
