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

KNOWN LIMITATION (see code review, staging..development): this means a single
misaligned base letter can cascade into every diacritic-bearing position in that
opcode span being counted as an error, even ones the hypothesis actually got right.
`evaluate_all` reports `skeleton_violation_rate` — the fraction of sentence pairs
that hit this branch at all — precisely so a DER/WDER result can be read alongside
a signal for whether it's likely inflated by this limitation, rather than trusting
the number blindly. A real fix (e.g. character-level edit-distance alignment instead
of base-letter-only difflib) is future work, not attempted here.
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
    word boundaries for WDER. A combining mark with no preceding base character
    (e.g. malformed byte-level model output that emits a mark before its base
    byte) is NOT discarded — it becomes its own unit with an empty-string base,
    so it's still counted as a diacritic-bearing position rather than silently
    vanishing from the score.

    All whitespace characters are canonicalized to a plain space before becoming
    a base. Discovered via real AfriADR data (bbj): the `target` column uses
    U+00A0 (non-breaking space) between some words while the matching `text`
    column uses a plain U+0020 space for the same position — an encoding
    inconsistency, not a meaningful difference, that would otherwise trip the
    skeleton-violation path on whitespace alone and pollute
    `skeleton_violation_rate` with noise unrelated to diacritics.
    """
    decomposed = unicodedata.normalize("NFD", text)
    units: list[LetterUnit] = []
    current_base: str | None = None
    current_marks: set[str] = set()
    seen_base = False

    def flush() -> None:
        nonlocal current_base, current_marks, seen_base
        if seen_base or current_marks:
            units.append(LetterUnit(current_base or "", frozenset(current_marks)))
        current_base = None
        current_marks = set()
        seen_base = False

    for ch in decomposed:
        if unicodedata.combining(ch):
            current_marks.add(ch)
        else:
            flush()
            current_base = " " if ch.isspace() else ch
            seen_base = True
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


def _check_same_length(references: list[str], hypotheses: list[str]) -> None:
    """jiwer raises on a references/hypotheses length mismatch; DER/WDER used to
    rely on zip() silently truncating to the shorter list instead, which hid the
    same class of pipeline bug (e.g. a filtering step dropping one hypothesis)
    that jiwer would have caught. Match jiwer's behavior instead of zip's.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"references and hypotheses must be the same length, got "
            f"{len(references)} and {len(hypotheses)}"
        )


def diacritic_marks_in_use(texts: list[str]) -> list[str]:
    """Return the sorted set of combining Unicode diacritic marks used across a
    list of strings. Public so callers (e.g. scripts/inspect_afriadr.py) derive
    a diacritic inventory from the exact same decomposition DER/WDER use,
    instead of a second, independently-maintained implementation that could
    silently drift from what the metrics actually score as a diacritic.
    """
    marks: set[str] = set()
    for text in texts:
        for unit in _to_letter_units(text):
            marks.update(unit.diacritics)
    return sorted(marks)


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


def _diacritic_errors_for_pair(ref: str, hyp: str) -> tuple[int, int, int, int, bool]:
    """Return (diacritic_errors, diacritic_bearing_positions, n_error_words,
    n_bearing_words, had_skeleton_violation) for one reference/hypothesis pair,
    aligned on base letters via difflib. Computes everything DER and WDER need
    in a single pass — no separate re-decomposition for the word-count denominator.
    """
    ref_units = _to_letter_units(ref)
    hyp_units = _to_letter_units(hyp)
    ref_bases = [u.base for u in ref_units]
    hyp_bases = [u.base for u in hyp_units]

    matcher = SequenceMatcher(a=ref_bases, b=hyp_bases, autojunk=False)

    errors = 0
    bearing = 0
    had_skeleton_violation = False
    error_word_indices: set[int] = set()
    ref_word_of_index: dict[int, int] = {}
    ref_words = _words(ref_units)
    for word_idx, idxs in enumerate(ref_words):
        for i in idxs:
            ref_word_of_index[i] = word_idx
    n_bearing_words = sum(
        1 for idxs in ref_words if any(ref_units[i].has_diacritic for i in idxs)
    )

    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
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
            # counts as both a bearing position and an error (see module docstring
            # KNOWN LIMITATION note — this can over-penalize; had_skeleton_violation
            # flags when this happened so callers can see the number may be inflated).
            had_skeleton_violation = True
            for ri in range(i1, i2):
                r_unit = ref_units[ri]
                if r_unit.has_diacritic:
                    bearing += 1
                    errors += 1
                    if ri in ref_word_of_index:
                        error_word_indices.add(ref_word_of_index[ri])

    return errors, bearing, len(error_word_indices), n_bearing_words, had_skeleton_violation


def _corpus_diacritic_stats(
    references: list[str], hypotheses: list[str]
) -> tuple[float, float, float]:
    """One pass over the corpus computing (der, wder, skeleton_violation_rate)
    together, so evaluate_all doesn't redo the same per-pair alignment 2-3x.
    """
    _check_same_length(references, hypotheses)
    total_errors = 0
    total_bearing = 0
    total_words_with_diacritics = 0
    total_word_errors = 0
    n_skeleton_violations = 0
    for ref, hyp in zip(references, hypotheses):
        errors, bearing, n_error_words, n_bearing_words, had_violation = (
            _diacritic_errors_for_pair(ref, hyp)
        )
        total_errors += errors
        total_bearing += bearing
        total_words_with_diacritics += n_bearing_words
        total_word_errors += n_error_words
        if had_violation:
            n_skeleton_violations += 1

    der = total_errors / total_bearing if total_bearing else 0.0
    wder = total_word_errors / total_words_with_diacritics if total_words_with_diacritics else 0.0
    skeleton_violation_rate = n_skeleton_violations / len(references) if references else 0.0
    return der, wder, skeleton_violation_rate


def compute_der(references: list[str], hypotheses: list[str]) -> float:
    """Diacritic error rate: errors at diacritic-bearing positions only, as a
    fraction of the reference's diacritic-bearing positions across the corpus.
    Returns 0.0 if the reference has no diacritics at all (undefined otherwise).
    """
    der, _wder, _rate = _corpus_diacritic_stats(references, hypotheses)
    return der


def compute_wder(references: list[str], hypotheses: list[str]) -> float:
    """Word-level diacritic error rate: fraction of diacritic-bearing words (i.e.
    words containing at least one diacritic in the reference) where the hypothesis
    doesn't fully match the reference's diacritics, across the corpus.
    """
    _der, wder, _rate = _corpus_diacritic_stats(references, hypotheses)
    return wder


def compute_skeleton_violation_rate(references: list[str], hypotheses: list[str]) -> float:
    """Fraction of sentence pairs where the hypothesis's base letters diverged
    from the reference's (see the module docstring's KNOWN LIMITATION note) —
    a diagnostic for how much DER/WDER on this batch might be inflated by that
    limitation, not a metric to optimize directly.
    """
    _der, _wder, rate = _corpus_diacritic_stats(references, hypotheses)
    return rate


def evaluate_all(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Compute the full metric suite for a batch of (reference, hypothesis) pairs."""
    der, wder, skeleton_violation_rate = _corpus_diacritic_stats(references, hypotheses)
    return {
        "cer": compute_cer(references, hypotheses),
        "wer": compute_wer(references, hypotheses),
        "der": der,
        "wder": wder,
        "bleu": compute_bleu(references, hypotheses),
        "chrf": compute_chrf(references, hypotheses),
        "skeleton_violation_rate": skeleton_violation_rate,
    }
