"""Tests for scripts/make_paper_tables.py.

The drift test is the important one: every committed table in paper_tables/ must equal
what the script produces from results/ right now. It fails when a result file changed
without the tables being regenerated, or when a table was edited by hand."""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_paper_tables", ROOT / "scripts" / "make_paper_tables.py")
mpt = importlib.util.module_from_spec(spec)
sys.modules["make_paper_tables"] = mpt
spec.loader.exec_module(mpt)


def test_committed_tables_match_the_results():
    built = mpt.build()
    committed = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "paper_tables").glob("*.md")}
    assert sorted(committed) == sorted(built), "paper_tables/ and the script disagree on which tables exist"
    stale = [name for name, text in built.items() if committed[name] != text]
    assert not stale, f"regenerate with scripts/make_paper_tables.py: {stale}"


@pytest.mark.parametrize("value, places, expected", [
    (0.3485, 3, "0.349"),   # Python's own format gives 0.348
    (0.0005, 3, "0.001"),
    (0.0596, 4, "0.0596"),
    (66.5277, 1, "66.5"),
])
def test_fixed_rounds_half_up_on_the_decimal_value(value, places, expected):
    assert mpt.fixed(value, places) == expected


def test_number_style_follows_the_draft():
    assert mpt.num(0.0602) == "0.0602"
    assert mpt.num(0.387) == "0.387"
    assert mpt.num(87.712, "bleu") == "87.71"


def test_std_never_rounds_to_zero():
    assert mpt.pm(0.918, 0.0004) == "0.918 $\\pm$ 0.0004"
    assert mpt.pm(0.0602, 0.0030) == "0.0602 $\\pm$ 0.0030"


def test_table3_bilstm_column_is_the_mean_and_sample_std_of_the_three_seeds():
    raw = json.loads((ROOT / "results" / "bilstm_crf_baseline_3seed.json").read_text(encoding="utf-8"))
    ders = [run["scores"]["der"] for run in raw["runs"]["fon"].values()]
    expected = mpt.pm(statistics.mean(ders), statistics.stdev(ders))
    assert expected in mpt.build()["table3_baselines"]
