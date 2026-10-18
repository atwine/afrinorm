"""Tests for scripts/summarize_extra_runs.py: the exact paired sign-flip test."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarize_extra_runs",
                                              ROOT / "scripts" / "summarize_extra_runs.py")
ser = importlib.util.module_from_spec(spec)
sys.modules["summarize_extra_runs"] = ser
spec.loader.exec_module(ser)


def test_all_differences_one_sign_gives_the_smallest_possible_p():
    # Only the observed signs and their mirror image reach the observed |mean|: 2 / 2^4.
    assert ser.exact_sign_flip_p([-1.0, -2.0, -3.0, -4.0]) == pytest.approx(2 / 16)


def test_balanced_differences_give_p_one():
    assert ser.exact_sign_flip_p([1.0, -1.0]) == pytest.approx(1.0)


def test_mean_std_is_the_sample_std():
    stats = ser.mean_std([1.0, 2.0, 3.0])
    assert (stats["mean"], stats["std"], stats["n"]) == (pytest.approx(2.0), pytest.approx(1.0), 3)
