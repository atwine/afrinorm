"""Evaluation metrics for diacritic restoration: CER, WER, DER, WDER, BLEU, ChrF.

CER is the headline metric (see docs/design.html, Section 4.4) — it correlates more
closely with human judgment than WER across morphologically distinct languages.

DER (diacritic error rate) and WDER (word-level diacritic error rate) are not provided
by any standard library (jiwer, sacrebleu, HF `evaluate` all lack them) — they're
implemented here from the definition used across the diacritic-restoration literature
(e.g. Ayoola et al. 2026, Malik et al. 2026):

    DER  = errors restricted to diacritic-bearing character positions, as a fraction
           of the reference's diacritic-bearing positions.
    WDER = the fraction of words containing at least one diacritic-bearing character
           in the reference where the hypothesis's diacritics don't fully match.

Both rely on the skeleton-preservation assumption (Section 4.2): base letters should
be unchanged by restoration, only diacritic marks should differ. Alignment between
reference and hypothesis "letter units" (a base character plus its combining marks)
is done with difflib on the base-letter sequence, so a hypothesis that violates
skeleton preservation (inserts/deletes/changes a base letter) still gets a sane,
non-crashing score rather than an exception — but every unaligned/substituted base
letter counts as a diacritic error too, since at that point the model has failed in a
way DER/WDER can't cleanly separate from a diacritic mistake.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import jiwer
import sacrebleu


@dataclass(frozen=True)
class LetterUnit:
    """One base character plus the combining diacritic marks attached to it."""

    base: str
    diacritics: frozenset[str]

    @property
    def has_diacritic(self) -> bool:
        return len(self.diacritics) > 0


def _to_letter_units(text: str) -> list[LetterUnit]:
    """Decompose text (NFD) into a sequence of (base, diacritics) letter units.

    Whitespace and punctuation become their own zero-diacritic units, preserving
    word boundaries for WDER.
    """
    decomposed = unicodedata.normalize("NFD", text)
    units: list[LetterUnit] = []
    current_base: str | None = None
    current_marks: set[str] = set()

    def flush() -> None:
        nonlocal current_base, current_marks
        if current_base is not None:
            units.append(LetterUnit(current_base, frozenset(current_marks)))
        current_base = None
        current_marks = set()

    for ch in decomposed:
        if unicodedata.combining(ch):
            current_marks.add(ch)
        else:
            flush()
            current_base = ch
    flush()
    return units


def _words(units: list[LetterUnit]) -> list[list[int]]:
    """Group letter-unit indices into words, split on whitespace units."""
    words: list[list[int]] = []
    current: list[int] = []
    for i, u in enumerate(units):
        if u.base.isspace():
            if current:
                words.append(current)
                current = []
        else:
            current.append(i)
    if current:
        words.append(current)
    return words


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    """Character error rate over a corpus (jiwer), as a fraction in [0, 1]."""
    return jiwer.cer(references, hypotheses)


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    """Word error rate over a corpus (jiwer), as a fraction in [0, 1]."""
    return jiwer.wer(references, hypotheses)


def compute_bleu(references: list[str], hypotheses: list[str]) -> float:
    """Corpus BLEU (sacrebleu), 0-100 scale."""
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


def compute_chrf(references: list[str], hypotheses: list[str]) -> float:
    """Corpus ChrF (sacrebleu), 0-100 scale."""
    return sacrebleu.corpus_chrf(hypotheses, [references]).score


def _diacritic_errors_for_pair(ref: str, hyp: str) -> tuple[int, int, int]:
    """Return (diacritic_errors, diacritic_bearing_positions, n_error_words) for one
    reference/hypothesis sentence pair, aligned on base letters via difflib.
    """
    ref_units = _to_letter_units(ref)
    hyp_units = _to_letter_units(hyp)
    ref_bases = [u.base for u in ref_units]
    hyp_bases = [u.base for u in hyp_units]

    matcher = SequenceMatcher(a=ref_bases, b=hyp_bases, autojunk=False)

    errors = 0
    bearing = 0
    error_word_indices: set[int] = set()
    ref_word_of_index: dict[int, int] = {}
    for word_idx, idxs in enumerate(_words(ref_units)):
        for i in idxs:
            ref_word_of_index[i] = word_idx

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                ri, hi = i1 + offset, j1 + offset
                r_unit, h_unit = ref_units[ri], hyp_units[hi]
                if r_unit.has_diacritic:
                    bearing += 1
                    if r_unit.diacritics != h_unit.diacritics:
                        errors += 1
                        if ri in ref_word_of_index:
                            error_word_indices.add(ref_word_of_index[ri])
        else:
            # replace / delete / insert — base letters themselves diverged.
            # Every reference position in this span that carries a diacritic
            # counts as both a bearing position and an error (see module docstring).
            for ri in range(i1, i2):
                r_unit = ref_units[ri]
                if r_unit.has_diacritic:
                    bearing += 1
                    errors += 1
                    if ri in ref_word_of_index:
                        error_word_indices.add(ref_word_of_index[ri])

    return errors, bearing, len(error_word_indices)


def compute_der(references: list[str], hypotheses: list[str]) -> float:
    """Diacritic error rate: errors at diacritic-bearing positions only, as a
    fraction of the reference's diacritic-bearing positions across the corpus.
    Returns 0.0 if the reference has no diacritics at all (undefined otherwise).
    """
    total_errors = 0
    total_bearing = 0
    for ref, hyp in zip(references, hypotheses):
        errors, bearing, _ = _diacritic_errors_for_pair(ref, hyp)
        total_errors += errors
        total_bearing += bearing
    return total_errors / total_bearing if total_bearing else 0.0


def _n_words_with_diacritics(ref: str) -> int:
    ref_units = _to_letter_units(ref)
    return sum(
        1 for idxs in _words(ref_units) if any(ref_units[i].has_diacritic for i in idxs)
    )


def compute_wder(references: list[str], hypotheses: list[str]) -> float:
    """Word-level diacritic error rate: fraction of diacritic-bearing words (i.e.
    words containing at least one diacritic in the reference) where the hypothesis
    doesn't fully match the reference's diacritics, across the corpus.
    """
    total_words_with_diacritics = 0
    total_word_errors = 0
    for ref, hyp in zip(references, hypotheses):
        _, _, n_error_words = _diacritic_errors_for_pair(ref, hyp)
        total_words_with_diacritics += _n_words_with_diacritics(ref)
        total_word_errors += n_error_words
    return total_word_errors / total_words_with_diacritics if total_words_with_diacritics else 0.0


def evaluate_all(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Compute the full metric suite for a batch of (reference, hypothesis) pairs."""
    return {
        "cer": compute_cer(references, hypotheses),
        "wer": compute_wer(references, hypotheses),
        "der": compute_der(references, hypotheses),
        "wder": compute_wder(references, hypotheses),
        "bleu": compute_bleu(references, hypotheses),
        "chrf": compute_chrf(references, hypotheses),
    }
