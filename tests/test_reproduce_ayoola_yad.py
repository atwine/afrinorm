"""Unit tests for the pure comparison logic in
scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py -- testable
without a real model or a real Kaggle run, per the task brief's "local tests"
section.
"""

import sys
from pathlib import Path

import pytest

# The script lives under scripts/, not src/, so it isn't on the package path --
# same pattern tests/test_validation_diagnostics.py (T7) uses for its Kaggle script.
_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "kaggle" / "reproduce_ayoola_yad"
sys.path.insert(0, str(_SCRIPT_DIR))

from reproduce_ayoola_yad import (
    PUBLISHED_RESULTS,
    compare_to_published,
    generate_predictions_checkpointed,
    is_within_tolerance,
    load_checkpoint,
)


def test_is_within_tolerance_exact_match():
    assert is_within_tolerance(actual=0.50, published=0.50, tolerance=0.10)


def test_is_within_tolerance_just_inside_the_boundary():
    # 10% of 0.50 is 0.05, so the true boundary is 0.55/0.45; nudged slightly
    # inward (0.549/0.451) to avoid asserting on exact float-equality at a
    # boundary that binary floating point can't represent exactly (0.55 -
    # 0.50 != 0.05 to the last bit).
    assert is_within_tolerance(actual=0.549, published=0.50, tolerance=0.10)
    assert is_within_tolerance(actual=0.451, published=0.50, tolerance=0.10)


def test_is_within_tolerance_just_outside_the_boundary():
    assert not is_within_tolerance(actual=0.56, published=0.50, tolerance=0.10)
    assert not is_within_tolerance(actual=0.44, published=0.50, tolerance=0.10)


def test_is_within_tolerance_handles_published_zero_without_raising():
    # No metric in this script is ever actually 0, but the function should
    # stay total (never raise ZeroDivisionError) rather than assume otherwise.
    assert is_within_tolerance(actual=0.0, published=0.0, tolerance=0.10)
    assert not is_within_tolerance(actual=0.1, published=0.0, tolerance=0.10)


def test_is_within_tolerance_default_tolerance_is_ten_percent():
    assert is_within_tolerance(actual=0.549, published=0.50)
    assert not is_within_tolerance(actual=0.56, published=0.50)


def test_compare_to_published_reports_delta_and_relative_diff():
    # Hand-picked afrinorm_scores: DER 10% worse (outside tolerance), CER
    # exactly matching (within tolerance) -- constructed to hit both branches.
    afrinorm_scores = dict(PUBLISHED_RESULTS)
    afrinorm_scores["der"] = PUBLISHED_RESULTS["der"] * 1.20  # +20%, outside +/-10%
    afrinorm_scores["cer"] = PUBLISHED_RESULTS["cer"]  # exact match

    comparison = compare_to_published(afrinorm_scores)

    assert comparison["der"]["afrinorm"] == pytest.approx(PUBLISHED_RESULTS["der"] * 1.20)
    assert comparison["der"]["delta"] == pytest.approx(PUBLISHED_RESULTS["der"] * 0.20)
    assert comparison["der"]["relative_diff"] == pytest.approx(0.20)
    assert comparison["der"]["within_tolerance"] is False

    assert comparison["cer"]["delta"] == pytest.approx(0.0)
    assert comparison["cer"]["relative_diff"] == pytest.approx(0.0)
    assert comparison["cer"]["within_tolerance"] is True


def test_compare_to_published_covers_every_published_metric():
    comparison = compare_to_published(dict(PUBLISHED_RESULTS))
    assert set(comparison.keys()) == set(PUBLISHED_RESULTS.keys())


def test_published_results_bleu_chrf_are_on_the_0_100_scale():
    # Paper reports BLEU 0.6872 / ChrF 0.8436 on a 0-1 scale; AfriNorm's
    # evaluate_all reports both on sacrebleu's native 0-100 scale. This test
    # guards against silently reintroducing the unconverted 0-1 values, which
    # would make every future BLEU/ChrF comparison silently wrong by ~100x.
    assert PUBLISHED_RESULTS["bleu"] == pytest.approx(68.72)
    assert PUBLISHED_RESULTS["chrf"] == pytest.approx(84.36)


# --- Checkpointing: a long-running generation job must never lose already-generated
# output to an interruption -- see load_checkpoint's docstring for why this exists
# (a real, non-monetary version of the lesson T8b's script learned the hard way). ---


def test_load_checkpoint_empty_when_file_absent(tmp_path):
    assert load_checkpoint(tmp_path / "missing.jsonl") == {}


def test_load_checkpoint_reads_index_to_hypothesis_mapping(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    checkpoint.write_text('{"index": 0, "hypothesis": "a"}\n{"index": 5, "hypothesis": "b"}\n', encoding="utf-8")
    assert load_checkpoint(checkpoint) == {0: "a", 5: "b"}


def test_generate_predictions_checkpointed_writes_one_line_per_sentence(tmp_path, monkeypatch):
    def fake_generate_predictions(model, tokenizer, texts, max_length, no_repeat_ngram_size, enforce_skeleton):
        return [f"hyp-{t}" for t in texts]

    monkeypatch.setattr("afrinorm.models.byt5.generate_predictions", fake_generate_predictions)
    checkpoint_path = tmp_path / "checkpoint.jsonl"

    hyps = generate_predictions_checkpointed(
        model=None, tokenizer=None, texts=["a", "b", "c"],
        checkpoint_path=checkpoint_path, max_length=64, chunk_size=2,
    )

    assert hyps == ["hyp-a", "hyp-b", "hyp-c"]
    assert load_checkpoint(checkpoint_path) == {0: "hyp-a", 1: "hyp-b", 2: "hyp-c"}


def test_generate_predictions_checkpointed_resumes_without_regenerating(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    checkpoint_path.write_text('{"index": 0, "hypothesis": "already-done"}\n', encoding="utf-8")

    calls = []

    def fake_generate_predictions(model, tokenizer, texts, max_length, no_repeat_ngram_size, enforce_skeleton):
        calls.extend(texts)
        return [f"new-{t}" for t in texts]

    monkeypatch.setattr("afrinorm.models.byt5.generate_predictions", fake_generate_predictions)

    hyps = generate_predictions_checkpointed(
        model=None, tokenizer=None, texts=["a", "b"],
        checkpoint_path=checkpoint_path, max_length=64, chunk_size=10,
    )

    # Index 0 ("a") was already checkpointed and must not be regenerated; only "b"
    # should hit the (fake) model.
    assert hyps == ["already-done", "new-b"]
    assert calls == ["b"]


def test_generate_predictions_checkpointed_survives_a_failure_partway(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    call_count = 0

    def flaky_generate_predictions(model, tokenizer, texts, max_length, no_repeat_ngram_size, enforce_skeleton):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("simulated crash")
        return [f"hyp-{t}" for t in texts]

    monkeypatch.setattr("afrinorm.models.byt5.generate_predictions", flaky_generate_predictions)

    with pytest.raises(RuntimeError, match="simulated crash"):
        generate_predictions_checkpointed(
            model=None, tokenizer=None, texts=["a", "b", "c", "d"],
            checkpoint_path=checkpoint_path, max_length=64, chunk_size=1,
        )

    # The first chunk's already-generated output is on disk even though the whole
    # run failed -- exactly the scenario this checkpointing exists to protect.
    assert load_checkpoint(checkpoint_path) == {0: "hyp-a"}
