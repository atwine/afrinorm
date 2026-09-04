"""Diacritic-complexity profiling: corpus-level information-theoretic metrics
quantifying how much a language's writing system depends on its diacritics,
per Cohen & Pinter, "The Degree of Language Diacriticity and Its Effect on
Tasks" (CAWL 2026, best student paper). Implemented to test their central
finding -- higher diacritic complexity predicts lower restoration accuracy --
against AfriNorm's own final Phase 1 DER numbers (docs/design.html Section
4.3, "Contribution 3").

Terminology, mapped onto this project's existing LetterUnit machinery
(afrinorm.eval.metrics._to_letter_units):
- a "rune" is one (base character, diacritic set) pair -- e.g. plain "a", or
  "a" plus an acute accent. Two LetterUnits with the same base and the same
  diacritic set are the same rune.
- "type" counts distinct runes; "token" counts occurrences in the corpus.

Four metrics, computed per language from its real AfriADR target-column text
(the correctly diacritized form -- what a restoration model should produce):

1. Rune Surprisal (RS) -- corpus-level conditional entropy H(rune | base
   char): how unpredictable a rune's diacritic form is given its base
   character, weighted by how often that rune actually occurs. High when a
   base character appears with several competing diacritic forms of similar
   probability; low when one form dominates.
2. Diacritic Token Surprisal (DTS) -- like RS, but scores each diacritic MARK
   on a rune independently and sums them, rather than treating the rune's
   full form as one unit. Distinguishes scripts that stack multiple marks on
   one base character (e.g. Yoruba's underdot + tone mark) from those that
   don't.
3. Diacritic Structural Surprisal (DSS) -- the same idea as DTS, but counts
   distinct rune TYPES per base character rather than weighting by how often
   each occurs -- a frequency-independent measure of how many different
   diacritic forms a base character can structurally take, regardless of
   which ones are common in practice.
4. Diacritic Density -- total diacritic mark occurrences / total base
   character occurrences. The simplest, most literal measure of "how many
   marks are there, relative to the text."

KNOWN LIMITATION: the source paper's exact aggregation from per-rune values
to one corpus-level number per metric is not fully reproduced here -- this
project does not have access to the paper's own reference implementation or
every notational detail, only its published metric definitions. The
aggregations below are this project's own, information-theoretically
motivated choice (a frequency-weighted average for RS/DTS, since both are
explicitly about how often things occur; a plain average over distinct types
for DSS, since it is defined as frequency-independent). Treat this as a
good-faith implementation of the metrics as described, not a certified
reproduction of the paper's own benchmark numbers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from afrinorm.eval.metrics import _to_letter_units


@dataclass(frozen=True)
class ComplexityProfile:
    """One language's diacritic-complexity profile."""

    lang: str
    rune_surprisal: float
    diacritic_token_surprisal: float
    diacritic_structural_surprisal: float
    diacritic_density: float
    n_base_chars: int
    n_diacritic_marks: int
    n_distinct_runes: int


def _is_letter_base(base: str) -> bool:
    """True for a single alphabetic base character -- excludes whitespace,
    punctuation, and the empty-string base _to_letter_units emits for a
    stray combining mark with no preceding letter, none of which are
    meaningful "base characters" for this profiling."""
    return len(base) == 1 and base.isalpha()


def compute_complexity_profile(lang: str, texts: list[str]) -> ComplexityProfile:
    """Compute the four Cohen & Pinter (2026) corpus-level diacritic-
    complexity metrics for one language from a list of correctly diacritized
    texts (e.g. the AfriADR `target` column across all splits).
    """
    rune_counts: dict[tuple[str, frozenset[str]], int] = defaultdict(int)
    base_counts: dict[str, int] = defaultdict(int)
    mark_counts_by_base: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_diacritic_marks = 0

    for text in texts:
        for unit in _to_letter_units(text):
            if not _is_letter_base(unit.base):
                continue
            rune_counts[(unit.base, unit.diacritics)] += 1
            base_counts[unit.base] += 1
            n_diacritic_marks += len(unit.diacritics)
            for mark in unit.diacritics:
                mark_counts_by_base[unit.base][mark] += 1

    n_base_chars = sum(base_counts.values())
    if n_base_chars == 0:
        return ComplexityProfile(lang, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)

    # Rune Surprisal: frequency-weighted conditional entropy H(rune | base).
    rune_surprisal = 0.0
    for (base, _diacritics), count in rune_counts.items():
        p_r_given_c = count / base_counts[base]
        p_r = count / n_base_chars
        rune_surprisal += p_r * (-math.log2(p_r_given_c))

    # Diacritic Token Surprisal: scores each mark on a rune independently
    # (sums surprisals for multi-mark runes) rather than the rune's full
    # form as one unit, then weights by how often that rune occurs.
    diacritic_token_surprisal = 0.0
    for (base, diacritics), count in rune_counts.items():
        if not diacritics:
            continue
        p_r = count / n_base_chars
        total_marks_on_base = sum(mark_counts_by_base[base].values())
        rune_dts = sum(
            -math.log2(mark_counts_by_base[base][mark] / total_marks_on_base)
            for mark in diacritics
        )
        diacritic_token_surprisal += p_r * rune_dts

    # Diacritic Structural Surprisal: type-level (not token-frequency) --
    # every distinct rune counts once regardless of how often it occurred.
    types_by_base: dict[str, set[frozenset[str]]] = defaultdict(set)
    for base, diacritics in rune_counts:
        types_by_base[base].add(diacritics)
    diacritic_structural_surprisal = 0.0
    n_types_with_diacritics = 0
    for base, diacritics in rune_counts:
        if not diacritics:
            continue
        n_types_with_diacritics += 1
        all_types = types_by_base[base]
        n_total_types = len(all_types)
        diacritic_structural_surprisal += sum(
            -math.log2(sum(1 for d in all_types if mark in d) / n_total_types)
            for mark in diacritics
        )
    if n_types_with_diacritics:
        diacritic_structural_surprisal /= n_types_with_diacritics

    diacritic_density = n_diacritic_marks / n_base_chars

    return ComplexityProfile(
        lang=lang,
        rune_surprisal=rune_surprisal,
        diacritic_token_surprisal=diacritic_token_surprisal,
        diacritic_structural_surprisal=diacritic_structural_surprisal,
        diacritic_density=diacritic_density,
        n_base_chars=n_base_chars,
        n_diacritic_marks=n_diacritic_marks,
        n_distinct_runes=len(rune_counts),
    )


def spearman_correlation(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation between two equal-length sequences.
    Preferred over Pearson here: the claim under test ("higher complexity
    predicts lower accuracy") is about ranking, not a linear relationship,
    and n is small (one point per language) where rank correlation is more
    robust to a single outlier than a fitted line. Returns 0.0 for constant
    input (avoids a NaN from divide-by-zero variance) or fewer than 2 points.
    """
    n = len(xs)
    if n != len(ys):
        raise ValueError(f"xs and ys must be the same length, got {n} and {len(ys)}")
    if n < 2:
        return 0.0

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                result[order[k]] = average_rank
            i = j + 1
        return result

    rank_x = ranks(xs)
    rank_y = ranks(ys)
    mean_x = sum(rank_x) / n
    mean_y = sum(rank_y) / n
    cov = sum((rx - mean_x) * (ry - mean_y) for rx, ry in zip(rank_x, rank_y))
    var_x = sum((rx - mean_x) ** 2 for rx in rank_x)
    var_y = sum((ry - mean_y) ** 2 for ry in rank_y)
    if var_x == 0 or var_y == 0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)
