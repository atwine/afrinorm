"""Tests for scripts/error_analysis.py (run plan #20)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("error_analysis", ROOT / "scripts" / "error_analysis.py")
ea = importlib.util.module_from_spec(spec)
sys.modules["error_analysis"] = ea
spec.loader.exec_module(ea)

LEXICON = ea.training_lexicon(["bá ba kó", "bà kó", "dé"])


def test_lexicon_groups_words_by_their_undiacritized_form():
    assert ea.group_of("ba", LEXICON) == "ambiguous"   # bá, ba, bà
    assert ea.group_of("ko", LEXICON) == "one_form"    # kó twice
    assert ea.group_of("zu", LEXICON) == "unseen"


def test_word_level_counts_errors_per_group():
    rows = [{"reference": "bá kó zú", "hypothesis": "ba kó zu"}]
    out = ea.word_level(rows, LEXICON)
    g = out["groups"]
    assert (g["ambiguous"]["words"], g["ambiguous"]["wrong"]) == (1, 1)
    assert (g["one_form"]["words"], g["one_form"]["wrong"]) == (1, 0)
    assert (g["unseen"]["words"], g["unseen"]["wrong"]) == (1, 1)
    assert out["wrong"] == 2
    assert out["ambiguous_detail"]["wrong"] == 1


def test_mark_level_classifies_missed_added_swapped_correct():
    rows = [{"reference": "bá kó de ti", "hypothesis": "ba kò dé ti"}]
    out = ea.mark_level(rows)
    assert out["outcomes"] == {"missed": 1, "swapped": 1, "added": 1}
    assert out["missed_by_mark"] == {"acute accent": 1}
    assert out["top_swaps"] == {"acute accent -> grave accent": 1}


def test_mark_level_skips_rows_whose_skeleton_differs():
    out = ea.mark_level([{"reference": "bá", "hypothesis": "bxá"}])
    assert out["rows_skipped_skeleton_mismatch"] == 1
