"""Unit tests for the helper functions lifted to module level in
scripts/kaggle/validation_diagnostics/validation_diagnostics.py.

These functions (classify_spans, casefold_der) were originally inline closures
in scripts/kaggle/rescore/rescore.py and couldn't be tested without a Kaggle
run. T7 lifted them to module-level functions so they're testable here. Every
expected value is hand-computed from the NFD decomposition and
SequenceMatcher alignment, not copied from a model run -- same convention as
tests/test_metrics.py.

The script under test imports afrinorm only at call time (the afrinorm package
isn't installed until the Kaggle kernel bootstrap runs), so these tests import
the functions directly -- they call into afrinorm.eval.metrics, which IS
installed in the local venv.
"""

# Import the module by file path -- it lives under scripts/kaggle/, not under
# src/, so it isn't on the package path. sys.path manipulation here keeps the
# test self-contained without adding a conftest.
import sys
from pathlib import Path

import pytest

_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "kaggle" / "validation_diagnostics"
sys.path.insert(0, str(_SCRIPT_DIR))

from validation_diagnostics import casefold_der, classify_spans


def test_classify_spans_identical_returns_zero_zero():
    # Identical text: no non-equal opcodes, so both counters stay at 0.
    assert classify_spans("Á", "Á") == (0, 0)


def test_classify_spans_pure_case_difference_on_diacritic_bearing_letter():
    # ref="Á" (U+00C1), hyp="á" (U+00E1).
    # NFD: Á = A + U+0301, á = a + U+0301.
    # Letter units: ref=[(A, {U+0301})], hyp=[(a, {U+0301})].
    # Bases: ref=["A"], hyp=["a"].
    # SequenceMatcher: one "replace" opcode (A -> a).
    # ref_span="A", hyp_span="a", casefold("A") == casefold("a") -> True -> case_only.
    # bearing = 1 (the one ref unit has_diacritic).
    # Expected: (case_only=1, real=0).
    assert classify_spans("Á", "á") == (1, 0)


def test_classify_spans_genuine_divergence_on_diacritic_bearing_letter():
    # ref="Á" (A + U+0301), hyp="B" (no diacritic).
    # Bases: ref=["A"], hyp=["B"].
    # "replace" opcode. casefold("A")="a" != casefold("B")="b" -> real.
    # bearing = 1.
    # Expected: (case_only=0, real=1).
    assert classify_spans("Á", "B") == (0, 1)


def test_classify_spans_case_difference_on_non_diacritic_letter_counts_zero():
    # ref="A", hyp="a" -- no diacritics on either side.
    # "replace" opcode, casefold match -> case_only path, but bearing=0
    # (neither unit has_diacritic). So (0, 0): a case difference that doesn't
    # touch a diacritic-bearing position isn't counted at all.
    assert classify_spans("A", "a") == (0, 0)


def test_classify_spans_mixed_case_and_real_divergence():
    # ref="Áb" (A+U+0301, b), hyp="áB" (a+U+0301, B).
    # Units: ref=[(A,{U+0301}), (b,{})], hyp=[(a,{U+0301}), (B,{})].
    # Bases: ref=["A","b"], hyp=["a","B"].
    # SequenceMatcher on ["A","b"] vs ["a","B"]: two "replace" opcodes
    #   (A->a) and (b->B), since neither pair is equal.
    # Span 1: "A" vs "a" -> casefold match -> case_only, bearing=1 -> case_only=1.
    # Span 2: "b" vs "B" -> casefold match -> case_only, bearing=0 -> +0.
    # Expected: (case_only=1, real=0).
    assert classify_spans("Áb", "áB") == (1, 0)


def test_classify_spans_truncation_counts_as_real_divergence():
    # ref="Áé" (A+U+0301, e+U+0301), hyp="Á" (A+U+0301) -- hyp is truncated.
    # Bases: ref=["A","e"], hyp=["A"].
    # SequenceMatcher: "equal" (A), then "delete" (e).
    # delete opcode: ref_span="e", hyp_span="" (empty).
    # ref_span != "" is True, but casefold("e") == casefold("") is False -> real.
    # bearing for the deleted span = 1 (e has U+0301).
    # Expected: (case_only=0, real=1).
    assert classify_spans("Áé", "Á") == (0, 1)


def test_casefold_der_identical_diacritics_is_zero():
    # Same text on both sides -> DER 0.0 regardless of case-folding.
    assert casefold_der(["Á"], ["Á"]) == 0.0


def test_casefold_der_case_difference_eliminates_error():
    # ref="Á" (A+U+0301), hyp="á" (a+U+0301).
    # Raw DER: bases A vs a -> "replace" (skeleton violation), bearing=1, fn=1
    #   -> DER = 1/1 = 1.0.
    # After casefold: ref="á", hyp="á" -> identical -> DER = 0.0.
    # So casefold_der should be 0.0 -- the entire raw DER was case.
    assert casefold_der(["Á"], ["á"]) == 0.0


def test_casefold_der_genuine_divergence_not_eliminated_by_casefold():
    # ref="Á" (A+U+0301), hyp="B" (no diacritic).
    # Raw DER: A vs B -> "replace", bearing=1, fn=1 -> DER=1.0.
    # After casefold: ref="á", hyp="b" -> a vs b still "replace", bearing=1,
    #   fn=1 -> DER=1.0. Case-folding doesn't help a genuine divergence.
    assert casefold_der(["Á"], ["B"]) == pytest.approx(1.0)


def test_casefold_der_no_diacritics_in_reference_returns_zero():
    # compute_der returns 0.0 when the reference has no diacritics at all
    # (undefined otherwise). Case-folding doesn't change that.
    assert casefold_der(["hello"], ["HELLO"]) == 0.0
