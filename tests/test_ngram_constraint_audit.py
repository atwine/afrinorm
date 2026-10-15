"""Unit tests for scripts/ngram_constraint_audit.py."""

import sys
from pathlib import Path

# The script lives under scripts/, not src/ -- same pattern tests/test_train_ext.py uses.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from ngram_constraint_audit import has_repeated_byte_ngram


def test_distinct_windows_are_allowed():
    assert not has_repeated_byte_ngram("abcdef")


def test_overlapping_repeat_counts():
    # "aaaa" has the window "aaa" at offsets 0 and 1.
    assert has_repeated_byte_ngram("aaaa")


def test_repeat_is_measured_in_utf8_bytes():
    # "ọ̀" is 5 bytes in UTF-8, so repeating it repeats 3-byte windows even
    # though no 3-character sequence repeats.
    assert has_repeated_byte_ngram("ọ̀rọ̀")
    assert not has_repeated_byte_ngram("ab")
