"""Unit tests for the pure helpers in scripts/train_bilstm_crf_local.py and
scripts/rescore_yad_nfd.py."""

import json
import sys
from pathlib import Path

import pytest

# The scripts live under scripts/, not src/ -- same pattern tests/test_train_ext.py uses.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from rescore_yad_nfd import load_predictions, score_normalization_forms
from train_bilstm_crf_local import aggregate


def test_aggregate_uses_sample_standard_deviation():
    runs = {
        "42": {"scores": {"der": 0.10, "cer": 0.02}},
        "43": {"scores": {"der": 0.12, "cer": 0.02}},
        "44": {"scores": {"der": 0.14, "cer": 0.02}},
    }
    agg = aggregate(runs)
    assert agg["der"]["mean"] == pytest.approx(0.12)
    assert agg["der"]["std"] == pytest.approx(0.02)  # sample std, not population (0.0163)
    assert agg["cer"]["std"] == 0.0
    assert agg["der"]["n_seeds"] == 3


def test_aggregate_single_seed_has_zero_std():
    assert aggregate({"42": {"scores": {"der": 0.5}}})["der"]["std"] == 0.0


def test_nfd_counts_each_combining_mark_as_a_character():
    # "ọ̀" is one character in NFC but three in NFD (o + dot below + grave).
    scores = score_normalization_forms(["ọ̀"], ["o"])
    assert scores["NFC"]["cer"] == pytest.approx(1.0)
    assert scores["NFD"]["cer"] == pytest.approx(2 / 3)
    # DER decomposes internally, so it is the same in both forms.
    assert scores["NFC"]["der"] == scores["NFD"]["der"]


def test_load_predictions_orders_by_index_and_rejects_gaps(tmp_path):
    path = tmp_path / "preds.jsonl"
    rows = [{"index": 1, "hypothesis": "b"}, {"index": 0, "hypothesis": "a"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert load_predictions(path, 2) == ["a", "b"]
    with pytest.raises(ValueError):
        load_predictions(path, 3)
