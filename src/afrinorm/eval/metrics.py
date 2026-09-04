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

DER is a RECALL measure, not accuracy: it only counts positions where the
*reference* carries a diacritic, so a hypothesis that adds spurious diacritics
where the reference has none is invisible to it (`compute_der(["abc"], ["ábć"])`
returns `0.0`) — confirmed as a real blind spot during a project audit
(`docs/proposed-updates.html`, finding C3). `diacritic_precision`/`diacritic_recall`/
`diacritic_f1` close this gap: precision counts spurious/over-diacritization as a
false positive, recall is exactly `1 - DER` by construction (same false-negative
count, same denominator — kept as two names because the literature reports DER,
not "1 - recall"). Read precision only alongside recall: a hypothesis that emits
no diacritics at all has zero false positives and trivially scores
`diacritic_precision = 1.0` despite being useless — see that function's docstring.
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


def _normalize_for_comparison(texts: list[str]) -> list[str]:
    """NFC-normalize a batch of strings before a plain string/character-diff
    comparison. `compute_der`/`compute_wder`/the diacritic precision family are
    self-protecting against mixed Unicode normalization forms (`_to_letter_units`
    always NFD-decomposes its input internally), but `jiwer`'s CER/WER do plain
    character/word comparison with no normalization step of its own — confirmed
    by reading jiwer's source (code review finding, development..feature/phase1-full-training).
    References are already NFC-normalized at the data-loading layer
    (`afrinorm.data.afriadr.normalize_unicode`), but a model's byte-level decoder
    output (`afrinorm.models.byt5.generate_predictions`) has no such guarantee,
    so normalizing here too keeps CER/WER correct regardless of the caller.
    """
    return [unicodedata.normalize("NFC", t) for t in texts]


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    """Character error rate over a corpus (jiwer), as a fraction in [0, 1]."""
    return jiwer.cer(_normalize_for_comparison(references), _normalize_for_comparison(hypotheses))


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    """Word error rate over a corpus (jiwer), as a fraction in [0, 1]."""
    return jiwer.wer(_normalize_for_comparison(references), _normalize_for_comparison(hypotheses))


def compute_bleu(references: list[str], hypotheses: list[str]) -> float:
    """Corpus BLEU (sacrebleu), 0-100 scale."""
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


def compute_chrf(references: list[str], hypotheses: list[str]) -> float:
    """Corpus ChrF (sacrebleu), 0-100 scale."""
    return sacrebleu.corpus_chrf(hypotheses, [references]).score


@dataclass(frozen=True)
class _PairStats:
    """Diacritic confusion counts for one reference/hypothesis pair, aligned on
    base letters via difflib. `tp + fn == bearing` always (see `_corpus_diacritic_stats`).
    """

    tp: int
    fp: int
    fn: int
    bearing: int
    n_error_words: int
    n_bearing_words: int
    had_skeleton_violation: bool


def _diacritic_stats_for_pair(ref: str, hyp: str) -> _PairStats:
    """Compute everything DER, WDER, and diacritic precision/recall/F1 need for
    one pair in a single pass — no separate re-decomposition per metric.
    """
    ref_units = _to_letter_units(ref)
    hyp_units = _to_letter_units(hyp)
    ref_bases = [u.base for u in ref_units]
    hyp_bases = [u.base for u in hyp_units]

    matcher = SequenceMatcher(a=ref_bases, b=hyp_bases, autojunk=False)

    tp = fp = fn = bearing = 0
    had_skeleton_violation = False
    error_word_indices: set[int] = set()
    ref_word_of_index: dict[int, int] = {}
    ref_words = _words(ref_units)
    for word_idx, idxs in enumerate(ref_words):
        for i in idxs:
            ref_word_of_index[i] = word_idx
    bearing_word_indices = {
        word_idx
        for word_idx, idxs in enumerate(ref_words)
        if any(ref_units[i].has_diacritic for i in idxs)
    }
    n_bearing_words = len(bearing_word_indices)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                ri, hi = i1 + offset, j1 + offset
                r_unit, h_unit = ref_units[ri], hyp_units[hi]
                if r_unit.has_diacritic:
                    bearing += 1
                    if r_unit.diacritics == h_unit.diacritics:
                        tp += 1
                    else:
                        fn += 1
                        if h_unit.has_diacritic:
                            # wrong mark emitted where a different one belonged --
                            # a substitution, which counts against precision too,
                            # not just recall.
                            fp += 1
                        if ri in ref_word_of_index:
                            error_word_indices.add(ref_word_of_index[ri])
                elif h_unit.has_diacritic:
                    fp += 1  # over-diacritization: reference carries none here
                    # Code review fix: this word may already be a "bearing word"
                    # (it has a diacritic elsewhere) that WDER's denominator
                    # counts -- if so, a spurious diacritic here means it no
                    # longer "fully matches" and must be counted as a WDER
                    # error too, not just a corpus-level false positive. Guard
                    # on bearing_word_indices, not just "in this word", since a
                    # word with zero reference diacritics isn't in WDER's
                    # denominator at all -- flagging it here would inflate the
                    # numerator without a matching denominator entry.
                    if (
                        ri in ref_word_of_index
                        and ref_word_of_index[ri] in bearing_word_indices
                    ):
                        error_word_indices.add(ref_word_of_index[ri])
        else:
            # replace / delete / insert — base letters themselves diverged.
            # Every reference position in this span that carries a diacritic
            # counts as both a bearing position and a false negative (see module
            # docstring KNOWN LIMITATION note — this can over-penalize;
            # had_skeleton_violation flags when this happened so callers can see
            # the number may be inflated). Any diacritic the hypothesis emits in
            # its own unaligned span counts as a false positive.
            had_skeleton_violation = True
            for ri in range(i1, i2):
                r_unit = ref_units[ri]
                if r_unit.has_diacritic:
                    bearing += 1
                    fn += 1
                    if ri in ref_word_of_index:
                        error_word_indices.add(ref_word_of_index[ri])
            for hi in range(j1, j2):
                if hyp_units[hi].has_diacritic:
                    fp += 1

    return _PairStats(
        tp=tp,
        fp=fp,
        fn=fn,
        bearing=bearing,
        n_error_words=len(error_word_indices),
        n_bearing_words=n_bearing_words,
        had_skeleton_violation=had_skeleton_violation,
    )


def _corpus_diacritic_stats(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """One pass over the corpus computing der/wder/skeleton_violation_rate and
    diacritic precision/recall/F1 together, so evaluate_all doesn't redo the
    same per-pair alignment repeatedly.
    """
    _check_same_length(references, hypotheses)
    total_tp = total_fp = total_fn = total_bearing = 0
    total_words_with_diacritics = 0
    total_word_errors = 0
    n_skeleton_violations = 0
    for ref, hyp in zip(references, hypotheses):
        stats = _diacritic_stats_for_pair(ref, hyp)
        total_tp += stats.tp
        total_fp += stats.fp
        total_fn += stats.fn
        total_bearing += stats.bearing
        total_words_with_diacritics += stats.n_bearing_words
        total_word_errors += stats.n_error_words
        if stats.had_skeleton_violation:
            n_skeleton_violations += 1

    der = total_fn / total_bearing if total_bearing else 0.0
    wder = total_word_errors / total_words_with_diacritics if total_words_with_diacritics else 0.0
    skeleton_violation_rate = n_skeleton_violations / len(references) if references else 0.0
    # recall is defined as exactly 1 - der (same false-negative count, same
    # denominator) rather than recomputed independently, so the two can never
    # silently drift apart.
    recall = 1.0 - der
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "der": der,
        "wder": wder,
        "skeleton_violation_rate": skeleton_violation_rate,
        "diacritic_precision": precision,
        "diacritic_recall": recall,
        "diacritic_f1": f1,
    }


def compute_der(references: list[str], hypotheses: list[str]) -> float:
    """Diacritic error rate: errors at diacritic-bearing positions only, as a
    fraction of the reference's diacritic-bearing positions across the corpus.
    Returns 0.0 if the reference has no diacritics at all (undefined otherwise).

    This is a RECALL measure — see the module docstring and
    `compute_diacritic_precision` for what it cannot see (spurious diacritics
    the hypothesis adds where the reference has none).
    """
    return _corpus_diacritic_stats(references, hypotheses)["der"]


def compute_wder(references: list[str], hypotheses: list[str]) -> float:
    """Word-level diacritic error rate: fraction of diacritic-bearing words (i.e.
    words containing at least one diacritic in the reference) where the hypothesis
    doesn't fully match the reference's diacritics, across the corpus.

    A word counts as an error both when the hypothesis gets a reference
    diacritic wrong/missing AND when it adds a spurious diacritic elsewhere in
    an otherwise-correct bearing word (code review fix: the latter case used to
    be silently excluded from the word-level count, even though it's counted
    at the corpus level by `compute_diacritic_precision`).
    """
    return _corpus_diacritic_stats(references, hypotheses)["wder"]


def compute_skeleton_violation_rate(references: list[str], hypotheses: list[str]) -> float:
    """Fraction of sentence pairs where the hypothesis's base letters diverged
    from the reference's (see the module docstring's KNOWN LIMITATION note) —
    a diagnostic for how much DER/WDER on this batch might be inflated by that
    limitation, not a metric to optimize directly.
    """
    return _corpus_diacritic_stats(references, hypotheses)["skeleton_violation_rate"]


def compute_diacritic_precision(references: list[str], hypotheses: list[str]) -> float:
    """Fraction of the hypothesis's diacritic marks that are actually correct:
    true positives / (true positives + false positives), across the corpus.
    Closes the DER blind spot (module docstring, finding C3): a hypothesis that
    adds diacritics where the reference has none, or the wrong diacritic where
    one belongs, is penalized here even though `compute_der` can't see it.

    Returns 1.0 if the hypothesis never emits a diacritic anywhere (no false
    positives is trivially true) — read this only alongside
    `compute_diacritic_recall`, which would be near 0.0 in that same case, or a
    useless "does nothing" hypothesis reads as perfect precision.

    Inherits the same base-letter-alignment limitation DER/WDER have (module
    docstring KNOWN LIMITATION): a skeleton violation counts every
    diacritic-bearing hypothesis unit in its unaligned span as a false
    positive too, so a low score here can reflect base-letter misalignment
    rather than genuine diacritic mistakes. Read `skeleton_violation_rate`
    alongside this, the same way you would alongside DER.
    """
    return _corpus_diacritic_stats(references, hypotheses)["diacritic_precision"]


def compute_diacritic_recall(references: list[str], hypotheses: list[str]) -> float:
    """Fraction of the reference's diacritic-bearing positions the hypothesis
    got exactly right. Defined as exactly `1 - compute_der(...)` — provided as
    its own name because the diacritic-restoration literature reports DER, not
    "1 - recall", but the two always agree by construction.
    """
    return _corpus_diacritic_stats(references, hypotheses)["diacritic_recall"]


def compute_diacritic_f1(references: list[str], hypotheses: list[str]) -> float:
    """Harmonic mean of `compute_diacritic_precision` and `compute_diacritic_recall`.
    0.0 if both are 0.0 (nothing correct, nothing to reconcile).

    Inherits `compute_diacritic_precision`'s skeleton-violation caveat via its
    precision component — read `skeleton_violation_rate` alongside this too.
    """
    return _corpus_diacritic_stats(references, hypotheses)["diacritic_f1"]


def compute_truncation_rate(
    references: list[str], hypotheses: list[str], threshold: float = 0.6
) -> float:
    """Fraction of hypotheses shorter than `threshold` times their reference's
    character length -- a real diagnostic (not just a defensive metric), first
    used to catch a `max_length` truncation bug that was reproducing itself
    across several one-off Kaggle scripts as a hand-copied inline expression
    (code review finding, development..feature/phase1-full-training) before
    being centralized here. Returns 0.0 if there are no hypotheses at all,
    matching every other `compute_*` function's empty-input convention rather
    than raising `ZeroDivisionError`.
    """
    _check_same_length(references, hypotheses)
    if not hypotheses:
        return 0.0
    n_truncated = sum(
        1 for hyp, ref in zip(hypotheses, references) if len(hyp) < threshold * len(ref)
    )
    return n_truncated / len(hypotheses)


def evaluate_all(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Compute the full metric suite for a batch of (reference, hypothesis) pairs."""
    diacritic_stats = _corpus_diacritic_stats(references, hypotheses)
    # Normalized once and reused for both jiwer calls -- compute_cer/compute_wer
    # each normalize internally too (needed when called standalone), which would
    # otherwise mean 4 passes over these two lists instead of 2 (code review
    # finding, staging..development).
    normalized_refs = _normalize_for_comparison(references)
    normalized_hyps = _normalize_for_comparison(hypotheses)
    return {
        "cer": jiwer.cer(normalized_refs, normalized_hyps),
        "wer": jiwer.wer(normalized_refs, normalized_hyps),
        "der": diacritic_stats["der"],
        "wder": diacritic_stats["wder"],
        "bleu": compute_bleu(references, hypotheses),
        "chrf": compute_chrf(references, hypotheses),
        "skeleton_violation_rate": diacritic_stats["skeleton_violation_rate"],
        "diacritic_precision": diacritic_stats["diacritic_precision"],
        "diacritic_recall": diacritic_stats["diacritic_recall"],
        "diacritic_f1": diacritic_stats["diacritic_f1"],
    }
