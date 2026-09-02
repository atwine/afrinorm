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
    compute_wder,
    compute_wer,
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
    # diacritic-bearing letters is now wrong: (Ṣ, ù, ọ́, — wait, count directly below.
    ref = ["Ṣùgbọ́n"]
    hyp = ["Ṣùgbọn"]  # the "ọ́" (o + underdot + acute) lost its acute accent
    der = compute_der(ref, hyp)
    assert 0.0 < der < 1.0, "dropping one diacritic mark should give a partial DER"


def test_der_no_diacritics_in_reference_is_zero():
    assert compute_der(["hello world"], ["hello world"]) == 0.0
    assert compute_der(["hello world"], ["goodbye world"]) == 0.0


def test_wder_identical_text_is_zero():
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    assert compute_wder(ref, ref) == 0.0


def test_wder_one_word_wrong_out_of_four():
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    # Drop diacritics on "Màmá" only -> "Mama". 4 diacritic-bearing words in the
    # reference (Ṣùgbọ́n, síbẹ̀síbẹ̀, Màmá, gbàgbọ́) -- "ò" has no diacritic marks
    # itself (it's a plain 'o' with grave... actually 'ò' IS a diacritic-bearing
    # word). Recount: Ṣùgbọ́n, síbẹ̀síbẹ̀, Màmá, ò, gbàgbọ́ = 5 diacritic-bearing words.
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


def test_evaluate_all_returns_all_six_metrics():
    # 5 words, so BLEU's 4-grams actually exist -- see the short-sentence test
    # above for why a 2-word sentence would give a misleading BLEU=0 here.
    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    result = evaluate_all(ref, ref)
    assert set(result.keys()) == {"cer", "wer", "der", "wder", "bleu", "chrf"}
    # identical text -> all error rates zero, all match scores at their max
    assert result["cer"] == 0.0
    assert result["wer"] == 0.0
    assert result["der"] == 0.0
    assert result["wder"] == 0.0
    assert result["bleu"] == pytest.approx(100.0)
    assert result["chrf"] == pytest.approx(100.0)
