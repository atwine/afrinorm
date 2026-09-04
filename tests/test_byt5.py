"""Unit tests for afrinorm.models.byt5.

Deliberately does NOT download the real 300M-param google/byt5-small
pretrained weights -- that's slow, network-heavy, and unnecessary for
testing the *mechanics* (tokenization, dataset shape, the training loop
wiring, generation). Uses the real (small, vocabulary-free) ByT5 tokenizer
plus a tiny randomly-initialized model with the same architecture family,
so these tests are fast and still exercise the real code paths.

Whether the *real* pretrained model actually learns to restore diacritics
is validated separately, for real, on Kaggle -- see scripts/kaggle/train/
and VALIDATION.md, the same "don't just unit-test it, run it for real"
approach Phase 0 used for the eval harness.
"""

from __future__ import annotations

import unicodedata

import pytest
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from afrinorm.data.afriadr import AfriADRExample
from afrinorm.models.byt5 import (
    DEFAULT_MODEL_NAME,
    TrainConfig,
    build_dataset,
    cleanup_intermediate_checkpoints,
    generate_predictions,
    project_to_skeleton,
)

TOKENIZER_NAME = DEFAULT_MODEL_NAME  # tokenizer download is small; no model weights


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


@pytest.fixture(scope="module")
def tiny_model(tokenizer):
    """A randomly-initialized model with ByT5's architecture family and
    vocab, but tiny dimensions -- fast to instantiate and run, not meant to
    produce meaningful output.
    """
    config = T5Config(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        d_ff=32,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=2,
        d_kv=8,
        decoder_start_token_id=0,
    )
    return T5ForConditionalGeneration(config)


EXAMPLES = [
    AfriADRExample(text="Sugbon", target="Ṣùgbọ́n"),
    AfriADRExample(text="Mama o gbagbo", target="Màmá ò gbàgbọ́"),
]


def test_build_dataset_has_expected_columns(tokenizer):
    dataset = build_dataset(EXAMPLES, tokenizer)
    assert set(dataset.column_names) >= {"input_ids", "attention_mask", "labels"}
    assert len(dataset) == len(EXAMPLES)


def test_build_dataset_roundtrips_text_and_target(tokenizer):
    dataset = build_dataset(EXAMPLES, tokenizer)
    for i, ex in enumerate(EXAMPLES):
        decoded_input = tokenizer.decode(dataset[i]["input_ids"], skip_special_tokens=True)
        decoded_label = tokenizer.decode(dataset[i]["labels"], skip_special_tokens=True)
        assert decoded_input == ex.text
        assert decoded_label == ex.target


def test_build_dataset_respects_max_length(tokenizer):
    long_text = "a" * 1000
    examples = [AfriADRExample(text=long_text, target=long_text)]
    dataset = build_dataset(examples, tokenizer, max_length=32)
    assert len(dataset[0]["input_ids"]) <= 32
    assert len(dataset[0]["labels"]) <= 32


def test_train_config_defaults_are_sane():
    config = TrainConfig(lang="yor", output_dir="/tmp/whatever")
    assert config.model_name == DEFAULT_MODEL_NAME
    assert config.num_train_epochs > 0
    assert config.per_device_train_batch_size > 0
    assert config.learning_rate > 0
    assert config.max_train_samples is None  # no cap by default -- real runs use all data


def test_generate_predictions_produces_one_string_per_input(tiny_model, tokenizer):
    # Not testing quality (tiny_model is random-initialized, output is noise) --
    # testing that the plumbing (batching, decode, return shape) is correct.
    texts = ["hello", "world", "a third example"]
    predictions = generate_predictions(tiny_model, tokenizer, texts, max_length=16, batch_size=2)
    assert len(predictions) == len(texts)
    assert all(isinstance(p, str) for p in predictions)


def test_generate_predictions_normalizes_output_to_nfc(tiny_model, tokenizer, monkeypatch):
    # Regression test (code review finding, development..feature/phase1-full-training):
    # the decoder's byte-level output has no Unicode normalization guarantee,
    # but references are always NFC (afrinorm.data.afriadr.normalize_unicode),
    # and jiwer's CER/WER do no normalization of their own -- an un-normalized
    # hypothesis could register a spurious character-level diff. Force a
    # deterministic decomposed (NFD) decode result to verify the fix directly,
    # rather than relying on the random tiny_model happening to produce
    # combining marks.
    nfd_text = unicodedata.normalize("NFD", "Ṣùgbọ́n")
    nfc_text = unicodedata.normalize("NFC", "Ṣùgbọ́n")
    assert nfd_text != nfc_text, "the two forms must actually differ for this test to mean anything"
    monkeypatch.setattr(tokenizer, "batch_decode", lambda *args, **kwargs: [nfd_text])

    predictions = generate_predictions(tiny_model, tokenizer, ["Sugbon"], max_length=16)

    assert predictions == [nfc_text]


def _skeleton(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char))


def test_project_to_skeleton_keeps_matching_model_diacritics():
    input_text = "Sugbon"
    model_output = "Ṣùgbọ́n"

    assert project_to_skeleton(input_text, model_output) == model_output


def test_project_to_skeleton_falls_back_for_a_changed_base_letter():
    input_text = "Sugbon"
    model_output = "Súkbón"

    assert project_to_skeleton(input_text, model_output) == "Súgbón"


@pytest.mark.parametrize(
    ("input_text", "model_output", "expected"),
    [("", "Ṣùgbọ́n", ""), ("Sugbon", "", "Sugbon")],
)
def test_project_to_skeleton_handles_empty_text(input_text, model_output, expected):
    assert project_to_skeleton(input_text, model_output) == expected


def test_project_to_skeleton_restores_the_full_input_after_truncated_output():
    input_text = "Sugbon ni"
    projected = project_to_skeleton(input_text, "Ṣùgbọ́n")

    assert projected == "Ṣùgbọ́n ni"
    assert _skeleton(projected) == _skeleton(input_text)


def test_cleanup_intermediate_checkpoints_removes_only_checkpoint_dirs(tmp_path):
    # Regression coverage for the shared helper (code review finding,
    # development..feature/phase1-full-training) extracted from 5 near-identical
    # copies of this exact cleanup across the Kaggle training scripts.
    final_dir = tmp_path / "final"
    final_dir.mkdir()
    checkpoint_1 = tmp_path / "checkpoint-100"
    checkpoint_1.mkdir()
    (checkpoint_1 / "model.bin").write_text("fake")
    checkpoint_2 = tmp_path / "checkpoint-200"
    checkpoint_2.mkdir()
    unrelated_file = tmp_path / "checkpoint-notes.txt"  # not a directory -- must survive
    unrelated_file.write_text("keep me")

    removed = cleanup_intermediate_checkpoints(final_dir)

    assert not checkpoint_1.exists()
    assert not checkpoint_2.exists()
    assert final_dir.exists()
    assert unrelated_file.exists()
    assert {p.name for p in removed} == {"checkpoint-100", "checkpoint-200"}


def test_cleanup_intermediate_checkpoints_no_op_when_none_exist(tmp_path):
    final_dir = tmp_path / "final"
    final_dir.mkdir()
    assert cleanup_intermediate_checkpoints(final_dir) == []


def test_tiny_end_to_end_training_runs_without_error(tiny_model, tokenizer, tmp_path):
    # Full mechanics check: DataCollatorForSeq2Seq + Seq2SeqTrainer actually
    # run a training step without erroring, using the tiny random model
    # directly (bypassing train_byt5's internal load_model_and_tokenizer,
    # which would download the real 300M-param weights).
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

    train_dataset = build_dataset(EXAMPLES, tokenizer)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=tiny_model)
    args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        report_to=[],
        logging_steps=1,
    )
    trainer = Seq2SeqTrainer(
        model=tiny_model,
        args=args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    result = trainer.train()
    assert result.training_loss is not None
