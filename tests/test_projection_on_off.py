"""Tests for scripts/projection_on_off.py (run plan #21)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("projection_on_off", ROOT / "scripts" / "projection_on_off.py")
pon = importlib.util.module_from_spec(spec)
sys.modules["projection_on_off"] = pon
spec.loader.exec_module(pon)


def test_collapse_whitespace_treats_no_break_space_and_tab_as_space():
    assert pon.collapse_whitespace("a b\t c  ") == "a b c"


def test_edit_distance():
    assert pon.edit_distance("kitten", "sitting") == 3
    assert pon.edit_distance("", "abc") == 3


def test_sentence_effects_ignores_whitespace_only_changes_and_counts_help_and_hurt():
    rows = [
        {"reference": "a bé", "hypothesis": "a bé", "hypothesis_unprojected": "a bé"},
        {"reference": "bé", "hypothesis": "bé", "hypothesis_unprojected": "bxé"},
        {"reference": "bé", "hypothesis": "be", "hypothesis_unprojected": "bé"},
        {"reference": "c", "hypothesis": "c", "hypothesis_unprojected": "c"},
    ]
    effects = pon.sentence_effects(rows)
    assert effects["changed"] == 3
    assert effects["changed_after_collapsing_whitespace"] == 2
    assert (effects["helped"], effects["hurt"], effects["tied"]) == (1, 1, 0)


def test_whitespace_inventory_names_code_points():
    assert pon.whitespace_inventory(["a b", "a b"]) == {"U+0020": 1, "U+00A0": 1}
