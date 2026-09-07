"""Unit tests for afrinorm.data.yad's pure helpers (no network -- load_split/
download_split themselves fetch from GitHub and aren't covered here).

The JSONL fixture text below is not invented -- it's copied verbatim from a
real line of `data/json/test/no_diac/greetings_test.json` and a real line of
`data/json/train/greetings_train.json` in https://github.com/ajesujoba/YAD
(fetched directly while writing this loader), so this test validates parsing
against the actual released format, not a guessed one.
"""

import unicodedata

import pytest

from afrinorm.data.yad import (
    _TEST_PATHS,
    YADExample,
    normalize_unicode,
    parse_jsonl_translation_pairs,
)


def test_parse_jsonl_translation_pairs_single_real_line():
    # Verbatim line from data/json/test/no_diac/greetings_test.json.
    raw = '{"translation": {"unyo": "E ku odun ajinde", "dcyo": "Ẹ kú ọdún àjínde"}}'
    result = parse_jsonl_translation_pairs(raw)
    assert result == [YADExample(text="E ku odun ajinde", target="Ẹ kú ọdún àjínde")]


def test_parse_jsonl_translation_pairs_multiple_lines():
    raw = (
        '{"translation": {"unyo": "E ku odun ajinde", "dcyo": "Ẹ kú ọdún àjínde"}}\n'
        '{"translation": {"unyo": "E ku odun ileya", "dcyo": "Ẹ kú ọdún iléyá"}}\n'
        '{"translation": {"unyo": "E nle o", "dcyo": "Ẹ ǹlẹ́ o"}}'
    )
    result = parse_jsonl_translation_pairs(raw)
    assert len(result) == 3
    assert result[0] == YADExample(text="E ku odun ajinde", target="Ẹ kú ọdún àjínde")
    assert result[2] == YADExample(text="E nle o", target="Ẹ ǹlẹ́ o")


def test_parse_jsonl_translation_pairs_skips_blank_lines():
    raw = (
        '{"translation": {"unyo": "E jiire", "dcyo": "Ẹ jíire"}}\n'
        "\n"
        "   \n"
        '{"translation": {"unyo": "O dabo", "dcyo": "Ó dábọ̀"}}\n'
    )
    result = parse_jsonl_translation_pairs(raw)
    assert len(result) == 2


def test_parse_jsonl_translation_pairs_empty_string_is_empty_list():
    assert parse_jsonl_translation_pairs("") == []


def test_parse_jsonl_translation_pairs_no_accent_condition_keeps_underdots():
    # Verbatim line from data/json/test/no_accent/greeting_test.json: the
    # underdot on "Ẹ" survives (only the tone accent is stripped elsewhere in
    # the sentence), unlike the no_diac condition's plain "E" for the same
    # source sentence -- confirms this loader doesn't hardcode one condition's
    # assumptions into the shared parsing function.
    raw = '{"translation": {"unyo": "Ẹ ku ọdun ajinde", "dcyo": "Ẹ kú ọdún àjínde"}}'
    result = parse_jsonl_translation_pairs(raw)
    assert result == [YADExample(text="Ẹ ku ọdun ajinde", target="Ẹ kú ọdún àjínde")]


def test_parse_jsonl_translation_pairs_normalizes_to_nfc():
    nfd_unyo = unicodedata.normalize("NFD", "ọdun")
    nfd_dcyo = unicodedata.normalize("NFD", "ọdún")
    raw = json_line(nfd_unyo, nfd_dcyo)
    result = parse_jsonl_translation_pairs(raw)
    assert result[0].text == unicodedata.normalize("NFC", nfd_unyo)
    assert result[0].target == unicodedata.normalize("NFC", nfd_dcyo)


def json_line(unyo: str, dcyo: str) -> str:
    import json

    return json.dumps({"translation": {"unyo": unyo, "dcyo": dcyo}})


def test_normalize_unicode_converts_nfd_to_nfc():
    nfd_form = unicodedata.normalize("NFD", "ọ́")
    nfc_form = unicodedata.normalize("NFC", "ọ́")
    assert nfd_form != nfc_form, "the two forms must actually differ for this test to mean anything"
    assert normalize_unicode(nfd_form) == nfc_form


def test_normalize_unicode_leaves_plain_ascii_unchanged():
    assert normalize_unicode("hello world") == "hello world"


def test_no_diac_test_path_is_yad_test_not_yad2_test():
    # Regression test: the paper explicitly states it uses yad_test.json
    # ("without perturbations"), not yad2_test.json ("applies all four
    # perturbation heuristics, including word deletion and word-order
    # swapping") -- an earlier version of this loader pointed at yad2 by
    # mistake, reasoning from an unrelated fact (byte-identity with the
    # repo's top-level test.json) that turned out not to be the right signal.
    assert _TEST_PATHS["no_diac"] == "data/json/test/no_diac/yad_test.json"
    assert "yad2" not in _TEST_PATHS["no_diac"]


def test_yad_example_is_frozen_dataclass_matching_afriadr_shape():
    # Mirrors AfriADRExample's (text, target) shape (task brief: "produces
    # the same (text, target) pairs AfriNorm's training/eval code already
    # expects") without importing AfriADRExample itself -- these are two
    # independent per-dataset loaders by this project's convention.
    ex = YADExample(text="a", target="b")
    with pytest.raises(AttributeError):
        ex.text = "changed"  # frozen -- must raise, not silently mutate
