"""Unit tests for afrinorm.data.afriadr's pure helpers (no network -- load_split
itself downloads from HuggingFace Hub and isn't covered here)."""

import unicodedata

from afrinorm.data.afriadr import normalize_unicode


def test_normalize_unicode_converts_nfd_to_nfc():
    # "ọ́" as NFD: base "o" + combining dot below + combining acute accent.
    nfd_form = unicodedata.normalize("NFD", "ọ́")
    nfc_form = unicodedata.normalize("NFC", "ọ́")
    assert nfd_form != nfc_form, "the two forms must actually differ for this test to mean anything"
    assert normalize_unicode(nfd_form) == nfc_form


def test_normalize_unicode_is_idempotent_on_already_nfc_text():
    nfc_form = unicodedata.normalize("NFC", "Ṣùgbọ́n")
    assert normalize_unicode(nfc_form) == nfc_form


def test_normalize_unicode_leaves_plain_ascii_unchanged():
    assert normalize_unicode("hello world") == "hello world"
