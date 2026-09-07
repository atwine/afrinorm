"""Unit tests for the pure env-var-override logic in
scripts/kaggle/train_3seed/train_3seed.py -- testable without any real
training or Kaggle run, per the task brief's own testing guidance.
"""

import sys
from pathlib import Path

# The script lives under scripts/, not src/, so it isn't on the package path --
# same pattern tests/test_validation_diagnostics.py (T7) and
# tests/test_reproduce_ayoola_yad.py (T8c) use for their Kaggle scripts.
_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "kaggle" / "train_3seed"
sys.path.insert(0, str(_SCRIPT_DIR))

from train_3seed import _resolve_subset


def test_resolve_subset_uses_hardcoded_default_when_env_var_unset(monkeypatch):
    monkeypatch.delenv("AFRINORM_T9_TEST_VAR", raising=False)
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", ["wol", "yor"]) == ["wol", "yor"]


def test_resolve_subset_uses_hardcoded_default_when_env_var_empty(monkeypatch):
    monkeypatch.setenv("AFRINORM_T9_TEST_VAR", "")
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", ["wol", "yor"]) == ["wol", "yor"]


def test_resolve_subset_overrides_with_env_var_when_set(monkeypatch):
    monkeypatch.setenv("AFRINORM_T9_TEST_VAR", "ibo,bbj")
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", ["wol", "yor"]) == ["ibo", "bbj"]


def test_resolve_subset_strips_whitespace_around_commas(monkeypatch):
    monkeypatch.setenv("AFRINORM_T9_TEST_VAR", " ibo , bbj ,fon")
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", []) == ["ibo", "bbj", "fon"]


def test_resolve_subset_single_value_no_comma(monkeypatch):
    monkeypatch.setenv("AFRINORM_T9_TEST_VAR", "yor")
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", ["wol"]) == ["yor"]


def test_resolve_subset_ignores_stray_trailing_comma(monkeypatch):
    # A trailing comma (e.g. "wol,yor,") shouldn't produce an empty-string entry.
    monkeypatch.setenv("AFRINORM_T9_TEST_VAR", "wol,yor,")
    assert _resolve_subset("AFRINORM_T9_TEST_VAR", []) == ["wol", "yor"]
