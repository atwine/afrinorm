"""Unit tests for the counting logic in scripts/mafand_diacritic_coverage.py."""

import sys
from pathlib import Path

# The script lives under scripts/, not src/, so it isn't on the package path --
# same pattern tests/test_train_ext.py uses.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from mafand_diacritic_coverage import split_coverage

from afrinorm.data.mafand_mt import strip_diacritics


def _coverage(targets: list[str]) -> dict:
    return split_coverage(targets, [strip_diacritics(t) for t in targets])


def test_base_letters_and_nbsp_are_not_marks():
    # Bambara's case: special letters plus a non-breaking space, no combining marks.
    stats = _coverage(["ɛ ɔ ɲ", "a b"])
    assert stats["n_sentences_with_marks"] == 0
    assert stats["n_marked_letters"] == 0
    assert stats["n_sentences_input_differs_from_target"] == 1
    assert stats["n_sentences_differing_only_in_whitespace"] == 1
    assert stats["non_space_whitespace"] == {"U+00A0": 1}
    assert stats["non_ascii_base_letters"] == {"ɛ": 1, "ɔ": 1, "ɲ": 1}


def test_combining_marks_are_counted_per_letter():
    stats = _coverage(["nsã kɔɔ", "Sacré à", "kɔɔ"])
    assert stats["n_sentences"] == 3
    assert stats["n_sentences_with_marks"] == 2
    assert stats["n_marked_letters"] == 3
    assert stats["fraction_sentences_with_marks"] == 2 / 3
    assert stats["marks"] == {
        "COMBINING TILDE": 1,
        "COMBINING ACUTE ACCENT": 1,
        "COMBINING GRAVE ACCENT": 1,
    }
    assert stats["n_sentences_differing_only_in_whitespace"] == 0
