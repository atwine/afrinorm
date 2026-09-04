"""Unit tests for afrinorm.eval.complexity — every expected value is hand-computed
from the metric definitions in that module's docstring, not copied from a run,
matching the convention in test_metrics.py."""

import pytest

from afrinorm.eval.complexity import compute_complexity_profile, spearman_correlation


def test_no_diacritics_gives_zero_everywhere():
    profile = compute_complexity_profile("test", ["cat dog", "dog cat"])
    assert profile.rune_surprisal == 0.0
    assert profile.diacritic_token_surprisal == 0.0
    assert profile.diacritic_structural_surprisal == 0.0
    assert profile.diacritic_density == 0.0
    assert profile.n_diacritic_marks == 0


def test_empty_input_does_not_crash():
    profile = compute_complexity_profile("test", [])
    assert profile.n_base_chars == 0
    assert profile.rune_surprisal == 0.0


def test_single_base_two_equiprobable_runes():
    # "a" appears plain twice and with an acute accent twice -- a coin flip
    # between two forms, so P(r|c)=0.5 for each -> RS = 1 bit exactly.
    profile = compute_complexity_profile("test", ["a á a á"])
    assert profile.rune_surprisal == pytest.approx(1.0)
    # Only one diacritic mark is ever used on "a", so once you know a mark
    # occurred, which mark it is is fully predictable -> DTS = 0.
    assert profile.diacritic_token_surprisal == pytest.approx(0.0)
    # Two distinct rune types share base "a" (plain, accented); the accented
    # type is the only one carrying its mark out of those 2 types -> DSS = 1 bit.
    assert profile.diacritic_structural_surprisal == pytest.approx(1.0)
    assert profile.diacritic_density == pytest.approx(0.5)
    assert profile.n_distinct_runes == 2


def test_multi_mark_rune_dts_sums_both_marks():
    # "o" appears plain, with a dot-below, and with both a dot-below and an
    # acute -- hand-computed from the module's DTS definition:
    #   mark counts on "o": dot-below occurs in 2 of 3 diacritic-bearing runes
    #   (2 occurrences), acute occurs in 1 (1 occurrence); total marks = 3.
    #   rune("o", {dot}): DTS = -log2(2/3) ~= 0.585, weight 1/3 -> 0.195
    #   rune("o", {dot, acute}): DTS = -log2(2/3) + -log2(1/3)
    #                                = 0.585 + 1.585 = 2.170, weight 1/3 -> 0.723
    #   total ~= 0.918
    profile = compute_complexity_profile("test", ["o", "ọ", "ọ́"])
    assert profile.diacritic_token_surprisal == pytest.approx(0.9183, abs=1e-3)
    assert profile.n_distinct_runes == 3


def test_higher_diacritic_density_language_scores_higher_density():
    sparse = compute_complexity_profile("sparse", ["a b c d e é"])
    dense = compute_complexity_profile("dense", ["á é í ó ú"])
    assert dense.diacritic_density > sparse.diacritic_density


def test_spearman_perfect_positive_correlation():
    assert spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_spearman_perfect_negative_correlation():
    assert spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_constant_input_is_zero_not_nan():
    assert spearman_correlation([1, 1, 1], [1, 2, 3]) == 0.0


def test_spearman_handles_tied_ranks():
    # ties get the average rank -- shouldn't crash or divide by zero.
    result = spearman_correlation([1, 1, 2, 3], [10, 20, 20, 30])
    assert -1.0 <= result <= 1.0


def test_spearman_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        spearman_correlation([1, 2], [1, 2, 3])
