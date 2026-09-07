"""Tests for MAFAND-MT parsing and diacritic stripping."""

import json
from pathlib import Path

import pytest

from afrinorm.data.config import load_language_config
from afrinorm.data.mafand_mt import LANGUAGE_PAIRS, load_split, strip_diacritics


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("nsã kɔɔ", "nsa kɔɔ"),  # Twi, en-twi/train.json
        ("Sacré", "Sacre"),  # Bambara, fr-bam/train.json
        ("ƒè", "ƒe"),  # Ewe, fr-ewe/train.json
        ("\u0301á\u00a0b", "a b"),  # malformed leading mark + whitespace convention
    ],
)
def test_strip_diacritics_preserves_base_letters(text: str, expected: str) -> None:
    assert strip_diacritics(text) == expected


@pytest.mark.parametrize(("lang", "source_key"), [("twi", "en"), ("bam", "fr"), ("ewe", "fr")])
def test_load_split_parses_real_pair_keys(tmp_path: Path, lang: str, source_key: str) -> None:
    pair_dir = tmp_path / LANGUAGE_PAIRS[lang]
    pair_dir.mkdir(parents=True)
    record = {"translation": {source_key: "ignored translation", lang: "á ƒ ɔ"}}
    (pair_dir / "train.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert load_split(lang, "train", data_dir=tmp_path)[0].text == "a ƒ ɔ"


@pytest.mark.parametrize(
    ("iso_code", "expected_marks"),
    [
        ("twi", ("̀", "́", "̂", "̃")),
        ("bam", ("́",)),
        ("ewe", ("̀", "́", "̂", "̃", "̈", "̌", "̧")),
    ],
)
def test_language_config_validates(iso_code: str, expected_marks: tuple[str, ...]) -> None:
    config = load_language_config(Path("configs/languages") / f"{iso_code}.yaml")
    assert config.iso_code == iso_code
    assert config.source_corpus == "mafand_mt"
    assert config.diacritic_inventory == expected_marks
