"""Unit tests for afrinorm.data.config."""

from pathlib import Path

import pytest
import yaml

from afrinorm.data.config import (
    VALID_EVAL_METRICS,
    LanguageConfigError,
    load_all_language_configs,
    load_language_config,
)
from afrinorm.eval.metrics import evaluate_all


def _write_yaml(path: Path, data: dict) -> Path:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return path


VALID_CONFIG = {
    "language": "yoruba",
    "iso_code": "yor",
    "script": "latin_extended",
    "diacritic_inventory": ["́", "̀", "̣"],
    "source_corpus": "afriadr",
    "skeleton_preserving": True,
    "eval_metrics": ["cer", "wer", "der", "wder", "chrf"],
}


def test_load_valid_config(tmp_path: Path):
    p = _write_yaml(tmp_path / "yor.yaml", VALID_CONFIG)
    cfg = load_language_config(p)
    assert cfg.language == "yoruba"
    assert cfg.iso_code == "yor"
    assert cfg.skeleton_preserving is True
    assert cfg.eval_metrics == ("cer", "wer", "der", "wder", "chrf")


def test_missing_required_field_raises(tmp_path: Path):
    data = dict(VALID_CONFIG)
    del data["iso_code"]
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="Missing required field"):
        load_language_config(p)


def test_invalid_source_corpus_raises(tmp_path: Path):
    data = dict(VALID_CONFIG, source_corpus="not_a_real_source")
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="Invalid source_corpus"):
        load_language_config(p)


def test_unknown_eval_metric_raises(tmp_path: Path):
    data = dict(VALID_CONFIG, eval_metrics=["cer", "not_a_metric"])
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="Unknown eval_metrics"):
        load_language_config(p)


def test_non_bool_skeleton_preserving_raises(tmp_path: Path):
    data = dict(VALID_CONFIG, skeleton_preserving="true")  # string, not bool
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="skeleton_preserving must be a boolean"):
        load_language_config(p)


def test_string_diacritic_inventory_raises_instead_of_silently_splitting(tmp_path: Path):
    # Regression test (code review finding): a YAML string scalar where a list
    # was intended used to silently coerce via tuple("ab") -> ('a', 'b') with
    # no error at all. Must now raise instead of loading a corrupted config.
    data = dict(VALID_CONFIG, diacritic_inventory="ab")
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="diacritic_inventory must be a list"):
        load_language_config(p)


def test_string_eval_metrics_raises_with_clear_message(tmp_path: Path):
    # A bare string like "cer" used to raise too (via the unknown-metrics check
    # on tuple("cer") -> ('c','e','r')), but with a confusing message that
    # didn't diagnose the real problem. Must now raise a clear, specific error.
    data = dict(VALID_CONFIG, eval_metrics="cer")
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(LanguageConfigError, match="eval_metrics must be a list"):
        load_language_config(p)


def test_load_all_skips_template_and_keys_by_iso_code(tmp_path: Path):
    _write_yaml(tmp_path / "yor.yaml", VALID_CONFIG)
    igbo = dict(VALID_CONFIG, language="igbo", iso_code="ibo")
    _write_yaml(tmp_path / "ibo.yaml", igbo)
    _write_yaml(tmp_path / "TEMPLATE.yaml", dict(VALID_CONFIG, iso_code="TEMPLATE"))

    configs = load_all_language_configs(tmp_path)
    assert set(configs.keys()) == {"yor", "ibo"}


def test_load_all_duplicate_iso_code_raises(tmp_path: Path):
    _write_yaml(tmp_path / "a.yaml", VALID_CONFIG)
    _write_yaml(tmp_path / "b.yaml", VALID_CONFIG)  # same iso_code "yor"
    with pytest.raises(LanguageConfigError, match="Duplicate iso_code"):
        load_all_language_configs(tmp_path)


def test_real_configs_load_and_skip_template():
    # Sanity check against the actual repo configs, not a tmp_path copy.
    repo_configs_dir = Path(__file__).parent.parent / "configs" / "languages"
    configs = load_all_language_configs(repo_configs_dir)
    # The 5 AfriADR and 3 MAFAND-MT languages, TEMPLATE.yaml excluded.
    assert set(configs.keys()) == {"bam", "bbj", "ewe", "fon", "ibo", "twi", "wol", "yor"}
    # Per-config check, not just the aggregate set of values (code review finding:
    # a set-only check would pass even if two configs swapped source_corpus values,
    # e.g. bbj.yaml mislabeled "mafand_mt" while a MAFAND-MT config was mislabeled
    # "afriadr" -- both values would still be present in the set, silently loading
    # a language with the wrong data-loading/stripping pipeline).
    expected_source_corpus = {
        "bam": "mafand_mt", "bbj": "afriadr", "ewe": "mafand_mt", "fon": "afriadr",
        "ibo": "afriadr", "twi": "mafand_mt", "wol": "afriadr", "yor": "afriadr",
    }
    for iso_code, cfg in configs.items():
        assert cfg.source_corpus == expected_source_corpus[iso_code]
        assert cfg.skeleton_preserving is True
        assert len(cfg.diacritic_inventory) > 0


def test_valid_eval_metrics_match_the_scorer():
    # Every score evaluate_all reports can be listed; the skeleton violation rate is reported
    # with every score as a diagnostic, so it is not one to choose.
    scores = evaluate_all(["ọ́kọ̀"], ["ọ́kọ̀"])
    assert VALID_EVAL_METRICS == set(scores) - {"skeleton_violation_rate"}


def test_real_configs_list_every_reported_metric():
    # The paper's Figure 2 draws bbj.yaml's list and Section 4.4 reports all nine metrics, so a
    # shipped config listing fewer would contradict the paper.
    repo_configs_dir = Path(__file__).parent.parent / "configs" / "languages"
    for iso_code, cfg in load_all_language_configs(repo_configs_dir).items():
        assert set(cfg.eval_metrics) == VALID_EVAL_METRICS, iso_code
