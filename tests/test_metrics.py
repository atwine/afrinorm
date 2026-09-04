"""Unit tests for afrinorm.eval.metrics — every expected value is hand-computed,
not copied from a model run, so these validate the harness itself (see
docs/design.html Phase 0: "validate the eval harness before writing training code").
"""

import pytest

from afrinorm.eval.metrics import (
    compute_bleu,
    compute_cer,
    compute_chrf,
    compute_der,
    compute_diacritic_f1,
    compute_diacritic_precision,
    compute_diacritic_recall,
    compute_skeleton_violation_rate,
    compute_wder,
    compute_wer,
    diacritic_marks_in_use,
    evaluate_all,
)


def test_cer_identical_text_is_zero():
    assert compute_cer(["hello world"], ["hello world"]) == 0.0


def test_cer_one_char_substitution():
    # "hello" -> "hallo": 1 substitution / 5 reference chars (jiwer ignores the space
    # in single-word comparisons the same way; using a single word keeps this exact).
    assert compute_cer(["hello"], ["hallo"]) == 1 / 5


def test_wer_one_word_substitution():
    # "the cat sat" -> "the dog sat": 1 word substitution / 3 reference words.
    assert compute_wer(["the cat sat"], ["the dog sat"]) == 1 / 3


def test_wer_identical_text_is_zero():
    assert compute_wer(["a b c"], ["a b c"]) == 0.0


def test_bleu_identical_text_is_100():
    score = compute_bleu(["the quick brown fox"], ["the quick brown fox"])
    assert score == pytest.approx(100.0)


def test_bleu_degenerates_to_zero_on_very_short_identical_sentences():
    # Documented, known BLEU limitation: with < 4 words there are no 4-grams at
    # all, so corpus BLEU's geometric mean collapses to 0 even for a perfect
    # match. This is real BLEU behavior, not a harness bug -- but it means BLEU
    # is unreliable on short/single-sentence inputs (like most unit tests, and
    # potentially short AfriADR sentences too). ChrF does not have this problem,
    # which is part of why CER/ChrF are favored over WER/BLEU for this project
    # (see docs/design.html Section 4.4).
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀"]  # 2 words -- no 4-grams exist
    assert compute_bleu(ref, ref) == 0.0


def test_chrf_identical_text_is_100():
    score = compute_chrf(["the quick brown fox"], ["the quick brown fox"])
    assert score == pytest.approx(100.0)


def test_der_identical_text_is_zero():
    # Ṣùgbọ́n has diacritics on multiple letters; identical hyp -> zero DER.
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀"]
    assert compute_der(ref, ref) == 0.0


def test_der_single_diacritic_dropped():
    # "Ṣùgbọ́n" with the acute accent on 'o' dropped -> "Ṣùgbọn". One of several
    # diacritic-bearing letters is now wrong.
    ref = ["Ṣùgbọ́n"]
    hyp = ["Ṣùgbọn"]  # the "ọ́" (o + underdot + acute) lost its acute accent
    der = compute_der(ref, hyp)
    assert 0.0 < der < 1.0, "dropping one diacritic mark should give a partial DER"


def test_der_no_diacritics_in_reference_is_zero():
    assert compute_der(["hello world"], ["hello world"]) == 0.0
    assert compute_der(["hello world"], ["goodbye world"]) == 0.0


def test_der_leading_orphan_combining_mark_is_not_silently_dropped():
    # Regression test (code review finding, staging..development): a combining
    # mark with no preceding base character used to be discarded entirely by
    # _to_letter_units, so a reference with a malformed leading mark and a
    # hypothesis missing that mark used to score a perfect DER=0.0 -- silently
    # hiding a real error. It must now be counted (base="" letter unit).
    ref = ["́x"]  # orphan combining acute accent + "x"
    hyp = ["x"]  # hypothesis has no trace of the mark at all
    assert compute_der(ref, hyp) > 0.0


def test_diacritic_precision_blind_spot_der_cannot_see():
    # The audit finding (docs/proposed-updates.html, C3) this closes: a
    # hypothesis that ADDS a diacritic where the reference has none scores a
    # perfect compute_der (it only looks at reference-bearing positions), but
    # must be caught by precision.
    ref = ["abc"]
    hyp = ["ábć"]
    assert compute_der(ref, hyp) == 0.0, "DER genuinely cannot see this -- that's the bug"
    assert compute_diacritic_precision(ref, hyp) == 0.0, "but precision must catch it"


def test_diacritic_precision_penalizes_wrong_mark_substitution():
    # A wrong diacritic where a correct one belongs is a false positive AND a
    # false negative -- it should hurt precision, not just recall/DER.
    ref = ["Ṣùgbọ́n"]  # 'o' has underdot + acute
    hyp = ["Ṣùgbọ̀n"]  # 'o' has underdot + GRAVE instead of acute -- wrong mark
    assert compute_der(ref, hyp) > 0.0
    assert compute_diacritic_precision(ref, hyp) < 1.0


def test_diacritic_recall_equals_one_minus_der():
    # Recall is defined as exactly 1 - DER (same false-negative count, same
    # denominator) -- this must hold across a mix of correct, missing, wrong,
    # and spurious diacritics, not just the identical-text trivial case.
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    hyp = ["Ṣùgbọn síbẹ̀síbẹ̀ mama ò gbagbo"]  # some dropped, one over-diacritized below
    assert compute_diacritic_recall(ref, hyp) == pytest.approx(1.0 - compute_der(ref, hyp))

    # And with a pure over-diacritization thrown in (DER unaffected, recall
    # therefore unaffected too, precision affected instead).
    ref2 = ["abc def"]
    hyp2 = ["ábc déf"]
    assert compute_diacritic_recall(ref2, hyp2) == pytest.approx(1.0 - compute_der(ref2, hyp2))


def test_diacritic_precision_perfect_score_is_vacuous_when_hypothesis_predicts_nothing():
    # Documented caveat in compute_diacritic_precision's docstring: a
    # do-nothing hypothesis has zero false positives and trivially scores
    # perfect precision -- must be read alongside recall, which is near 0 here.
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀"]
    hyp = ["Sugbon sibesibe"]  # no diacritics restored at all
    assert compute_diacritic_precision(ref, hyp) == 1.0
    assert compute_diacritic_recall(ref, hyp) == 0.0


def test_diacritic_f1_combines_precision_and_recall():
    ref = ["Ṣùgbọ́n"]
    hyp = ["Ṣùgbọ́n"]  # identical -- perfect precision and recall
    assert compute_diacritic_f1(ref, hyp) == 1.0

    ref2 = ["Ṣùgbọ́n"]
    hyp2 = ["Sugbon"]  # nothing restored -- precision vacuous 1.0, recall 0.0 -> F1 0.0
    assert compute_diacritic_f1(ref2, hyp2) == 0.0


def test_wder_identical_text_is_zero():
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    assert compute_wder(ref, ref) == 0.0


def test_wder_one_word_wrong_out_of_four():
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    # Drop diacritics on "Màmá" only -> "Mama". 5 diacritic-bearing words in the
    # reference (Ṣùgbọ́n, síbẹ̀síbẹ̀, Màmá, ò, gbàgbọ́).
    hyp = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Mama ò gbàgbọ́"]
    wder = compute_wder(ref, hyp)
    assert wder == 1 / 5


def test_skeleton_violation_does_not_crash():
    # A hypothesis that inserts an extra base letter should still produce a score,
    # not an exception -- this is the "unaligned base letter counts as an error too"
    # behavior documented in the module docstring.
    ref = ["Ṣùgbọ́n"]
    hyp = ["Ṣùgbxọ́n"]  # extra 'x' inserted
    der = compute_der(ref, hyp)
    assert der >= 0.0


def test_whitespace_variants_do_not_trigger_skeleton_violation():
    # Regression test for a real finding on live AfriADR data (bbj): the
    # `target` column uses U+00A0 (non-breaking space) where `text` uses a
    # plain U+0020 space at the same position -- an encoding inconsistency,
    # not a real mismatch. Must not be treated as a skeleton violation.
    ref = ["a b"]  # non-breaking space
    hyp = ["a b"]  # plain space
    assert compute_skeleton_violation_rate(ref, hyp) == 0.0


def test_skeleton_violation_rate_flags_base_letter_mismatches():
    ref = ["Ṣùgbọ́n"]
    hyp_violating = ["Ṣùgbxọ́n"]  # extra 'x' inserted -- a skeleton violation
    hyp_clean = ["Ṣùgbọ́n"]  # identical -- no violation
    assert compute_skeleton_violation_rate(ref, hyp_violating) == 1.0
    assert compute_skeleton_violation_rate(ref, hyp_clean) == 0.0


def test_der_wder_raise_on_length_mismatch():
    # Regression test (code review finding): zip() used to silently truncate to
    # the shorter list on a references/hypotheses length mismatch, hiding a
    # class of pipeline bug that compute_cer/compute_wer (via jiwer) already
    # catch. DER/WDER must now raise too, not silently score a truncated batch.
    refs = ["a", "b", "c"]
    hyps = ["a", "b"]
    with pytest.raises(ValueError, match="same length"):
        compute_der(refs, hyps)
    with pytest.raises(ValueError, match="same length"):
        compute_wder(refs, hyps)
    with pytest.raises(ValueError, match="same length"):
        evaluate_all(refs, hyps)


def test_diacritic_marks_in_use():
    # Public helper scripts/inspect_afriadr.py now uses instead of its own
    # duplicate implementation (code review finding) -- must agree exactly
    # with what _to_letter_units/DER/WDER treat as a diacritic.
    texts = ["Ṣùgbọ́n", "hello world"]
    marks = diacritic_marks_in_use(texts)
    assert marks == sorted(marks), "should be returned sorted"
    assert len(marks) > 0
    assert all(len(m) == 1 for m in marks), "each entry is one combining character"


def test_evaluate_all_returns_all_ten_metrics():
    # 5 words, so BLEU's 4-grams actually exist -- see the short-sentence test
    # above for why a 2-word sentence would give a misleading BLEU=0 here.
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    result = evaluate_all(ref, ref)
    assert set(result.keys()) == {
        "cer",
        "wer",
        "der",
        "wder",
        "bleu",
        "chrf",
        "skeleton_violation_rate",
        "diacritic_precision",
        "diacritic_recall",
        "diacritic_f1",
    }
    # identical text -> all error rates zero, all match scores at their max
    assert result["cer"] == 0.0
    assert result["wer"] == 0.0
    assert result["der"] == 0.0
    assert result["wder"] == 0.0
    assert result["bleu"] == pytest.approx(100.0)
    assert result["chrf"] == pytest.approx(100.0)
    assert result["skeleton_violation_rate"] == 0.0
    assert result["diacritic_precision"] == 1.0
    assert result["diacritic_recall"] == 1.0
    assert result["diacritic_f1"] == 1.0
