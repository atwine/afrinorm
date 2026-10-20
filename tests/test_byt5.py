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

import numpy as np
import pytest
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from afrinorm.data.afriadr import AfriADRExample
from afrinorm.eval.metrics import compute_cer
from afrinorm.models.byt5 import (
    DEFAULT_MODEL_NAME,
    TrainConfig,
    aggregate_seed_results,
    build_compute_metrics,
    build_dataset,
    cleanup_intermediate_checkpoints,
    generate_predictions,
    project_to_skeleton,
    train_byt5,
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


def test_cache_all_special_ids_does_not_leak_across_instances():
    # Regression test (code review finding, development..feature/t9-server-
    # training): _cache_all_special_ids must patch each tokenizer instance
    # separately, not the shared underlying class -- a class-level patch
    # would make the second-loaded tokenizer's cached ids silently leak onto
    # the first one still in use (e.g. two loads for different model_names).
    from afrinorm.models.byt5 import _cache_all_special_ids

    tok_a = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tok_b = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    base_class = type(tok_a)
    assert type(tok_a) is type(tok_b)  # same class before either is cached

    _cache_all_special_ids(tok_a)
    _cache_all_special_ids(tok_b)

    assert type(tok_a) is not type(tok_b)  # each got its own private subclass
    assert type(tok_a) is not base_class
    assert tok_a.all_special_ids == tok_b.all_special_ids  # same real tokenizer, same ids
    assert tok_a.all_special_ids  # non-empty, real values, not a stub


def test_train_config_defaults_are_sane():
    config = TrainConfig(lang="yor", output_dir="/tmp/whatever")
    assert config.model_name == DEFAULT_MODEL_NAME
    assert config.num_train_epochs > 0
    assert config.per_device_train_batch_size > 0
    assert config.learning_rate > 0
    assert config.max_train_samples is None  # no cap by default -- real runs use all data


def test_train_config_metric_for_best_model_defaults_to_loss():
    # Regression test (T9): every existing caller that doesn't pass this
    # field must keep today's exact behavior (Trainer's own default
    # best-checkpoint selection by eval loss).
    config = TrainConfig(lang="yor", output_dir="/tmp/whatever")
    assert config.metric_for_best_model == "loss"


def test_train_byt5_refuses_eval_groups_with_an_eval_cap():
    # The cap would cut the pooled eval set across language blocks, so the
    # group sizes would no longer match. Raised before any model is loaded.
    config = TrainConfig(lang="joint", output_dir="/tmp/whatever", metric_for_best_model="cer",
                         eval_group_sizes=(2, 3), max_eval_samples=4)
    with pytest.raises(ValueError, match="max_eval_samples"):
        train_byt5(config, [], [])


def test_train_byt5_refuses_eval_groups_with_loss_selection():
    # Loss is not computed per language, so the groups would be silently ignored.
    config = TrainConfig(lang="joint", output_dir="/tmp/whatever", eval_group_sizes=(2, 3))
    with pytest.raises(ValueError, match="selection metric"):
        train_byt5(config, [], [])


class _StubTokenizer:
    """Minimal stand-in for a real tokenizer: batch_decode looks up each
    token-id sequence (as a tuple, for hashability) in a fixed mapping. No
    real vocabulary or model needed -- this isolates build_compute_metrics'
    own decode-then-score wiring (the -100 replacement, the tuple-unwrapping,
    the returned dict shape) from tokenization correctness itself, which is
    already covered by test_build_dataset_roundtrips_text_and_target using
    the real tokenizer.
    """

    pad_token_id = 0

    def __init__(self, decode_map: dict[tuple[int, ...], str]):
        self._decode_map = decode_map

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [self._decode_map[tuple(int(t) for t in seq)] for seq in sequences]


def test_build_compute_metrics_decodes_and_scores_cer():
    # "hallo" vs "hello": 1 character substitution / 5 reference characters.
    tokenizer = _StubTokenizer({(1, 2, 3): "hello", (4, 5, 6): "hallo"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer")

    predictions = np.array([[4, 5, 6]])
    labels = np.array([[1, 2, 3]])
    result = compute_metrics((predictions, labels))

    assert result == {"cer": pytest.approx(compute_cer(["hello"], ["hallo"]))}
    assert result == {"cer": pytest.approx(1 / 5)}


def test_build_compute_metrics_replaces_label_padding_before_decoding():
    # -100 marks label positions the loss ignores (Seq2SeqTrainer's own
    # padding convention) -- must be swapped to pad_token_id (0 here) before
    # lookup, not passed through as-is (a real tokenizer would choke on -100).
    tokenizer = _StubTokenizer({(1, 2, 0): "hello", (1, 2, 3): "hell"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer")

    predictions = np.array([[1, 2, 3]])
    labels = np.array([[1, 2, -100]])  # decodes to "hello" only after replacement
    result = compute_metrics((predictions, labels))

    assert result == {"cer": pytest.approx(compute_cer(["hello"], ["hell"]))}


def test_build_compute_metrics_replaces_prediction_padding_before_decoding():
    # Regression test (code review finding, found via a real, 100%-
    # reproducible crash on fon's full eval set): Trainer's own cross-batch
    # eval concatenation pads variable-length generated sequences with -100
    # too, not just labels. Predictions must get the same -100 ->
    # pad_token_id swap before decoding, or a real tokenizer's
    # _convert_id_to_token chokes on the negative sentinel.
    tokenizer = _StubTokenizer({(1, 2, 0): "hello", (1, 2, 3): "hell"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer")

    predictions = np.array([[1, 2, -100]])  # decodes to "hello" only after replacement
    labels = np.array([[1, 2, 3]])
    result = compute_metrics((predictions, labels))

    assert result == {"cer": pytest.approx(compute_cer(["hell"], ["hello"]))}


def test_build_compute_metrics_unwraps_tuple_predictions():
    # Some HF versions return (generated_tokens, ...) from
    # Seq2SeqTrainer's prediction_step when predict_with_generate=True.
    tokenizer = _StubTokenizer({(1, 2, 3): "hello", (1, 2, 3, 4): "hello!"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer")

    predictions_tuple = (np.array([[1, 2, 3, 4]]), np.array([[0, 0, 0]]))  # extra output ignored
    labels = np.array([[1, 2, 3]])
    result = compute_metrics((predictions_tuple, labels))

    assert result == {"cer": pytest.approx(compute_cer(["hello"], ["hello!"]))}


def test_build_compute_metrics_with_groups_averages_each_group_equally():
    # Group 1 (one sentence) is perfect, group 2 (two sentences) has CER 0.2 on its
    # 10 characters; equal weight gives 0.1, not the pooled 2/15.
    tokenizer = _StubTokenizer({(1,): "abcde", (2,): "hello", (3,): "hallo", (4,): "world",
                                (5,): "wurld"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer", group_sizes=(1, 2))
    predictions = np.array([[1], [3], [5]])
    labels = np.array([[1], [2], [4]])
    result = compute_metrics((predictions, labels))
    assert result == {"cer": pytest.approx(0.1)}  # (0.0 + 2/10) / 2, worked out by hand
    assert result["cer"] != pytest.approx(2 / 15)  # the pooled score it must not return


def test_build_compute_metrics_with_groups_refuses_a_size_mismatch():
    tokenizer = _StubTokenizer({(1,): "a"})
    compute_metrics = build_compute_metrics(tokenizer, metric_name="cer", group_sizes=(2,))
    with pytest.raises(ValueError, match="sum to 2"):
        compute_metrics((np.array([[1]]), np.array([[1]])))


def test_build_compute_metrics_rejects_an_unknown_metric_name():
    tokenizer = _StubTokenizer({})
    with pytest.raises(ValueError, match="cer"):
        build_compute_metrics(tokenizer, metric_name="not-a-real-metric")


def test_aggregate_seed_results_computes_mean_and_sample_stdev():
    per_seed_scores = [
        {"der": 0.10, "cer": 0.05},
        {"der": 0.20, "cer": 0.07},
        {"der": 0.30, "cer": 0.06},
    ]
    result = aggregate_seed_results(per_seed_scores)

    # Hand-computed: mean(0.10, 0.20, 0.30) = 0.20; sample stdev (ddof=1) = 0.1.
    assert result["der"]["mean"] == pytest.approx(0.20)
    assert result["der"]["std"] == pytest.approx(0.1)
    # Hand-computed: mean(0.05, 0.07, 0.06) = 0.06.
    assert result["cer"]["mean"] == pytest.approx(0.06)
    assert result["cer"]["std"] == pytest.approx(0.01)


def test_aggregate_seed_results_single_run_has_zero_std():
    result = aggregate_seed_results([{"der": 0.15}])
    assert result["der"]["mean"] == pytest.approx(0.15)
    assert result["der"]["std"] == 0.0


def test_aggregate_seed_results_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        aggregate_seed_results([])


def test_aggregate_seed_results_rejects_mismatched_metric_keys():
    with pytest.raises(ValueError, match="same metric keys"):
        aggregate_seed_results([{"der": 0.1}, {"cer": 0.1}])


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


def test_tiny_end_to_end_eval_with_compute_metrics_wired_in(tiny_model, tokenizer, tmp_path):
    # Real-integration companion to the mocked build_compute_metrics tests
    # above: runs an actual Seq2SeqTrainer.evaluate() with a real
    # (tiny, random) model and the real tokenizer, predict_with_generate=True
    # and compute_metrics wired in exactly as train_byt5 does for a non-"loss"
    # metric_for_best_model. A mocked-tokenizer test alone can't catch a
    # wrong assumption about EvalPrediction's real shape (e.g. numpy array
    # dtype/padding) -- this can, without needing the real 300M-param
    # pretrained weights (T9 is the heaviest/most expensive task attempted so
    # far; catching a wiring bug here is much cheaper than on Kaggle).
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

    eval_dataset = build_dataset(EXAMPLES, tokenizer)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=tiny_model)
    args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path),
        per_device_eval_batch_size=2,
        predict_with_generate=True,
        generation_max_length=16,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=tiny_model,
        args=args,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=build_compute_metrics(tokenizer, metric_name="cer"),
    )
    metrics = trainer.evaluate()

    assert "eval_cer" in metrics
    assert isinstance(metrics["eval_cer"], float)
    assert metrics["eval_cer"] >= 0.0  # tiny_model's output is noise, but CER is never negative


@pytest.mark.parametrize(
    ("metric_for_best_model", "expect_generation_max_length"),
    [("loss", False), ("cer", True)],
)
def test_generation_max_length_only_set_when_metric_for_best_model_opts_in(
    tiny_model, tokenizer, tmp_path, monkeypatch, metric_for_best_model, expect_generation_max_length
):
    # Regression test (code review finding, development..feature/t9-server-
    # training): generation_max_length must stay scoped to callers that
    # actually opt into CER/DER checkpoint selection. Every OTHER existing
    # caller of train_byt5 (metric_for_best_model="loss", the default) gets
    # an eval-time generate() call whose output nothing consumes -- setting
    # generation_max_length there would only add real time/memory cost for
    # zero benefit, for scripts never tested against that extra cost.
    import afrinorm.models.byt5 as byt5_module

    captured_kwargs = {}
    real_args_cls = byt5_module.Seq2SeqTrainingArguments

    def capturing_args(**kwargs):
        captured_kwargs.update(kwargs)
        return real_args_cls(**kwargs)

    monkeypatch.setattr(byt5_module, "load_model_and_tokenizer", lambda model_name: (tiny_model, tokenizer))
    monkeypatch.setattr(byt5_module, "Seq2SeqTrainingArguments", capturing_args)

    config = TrainConfig(
        lang="yor",
        output_dir=str(tmp_path),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        metric_for_best_model=metric_for_best_model,
    )
    byt5_module.train_byt5(config, EXAMPLES, EXAMPLES)

    assert ("generation_max_length" in captured_kwargs) is expect_generation_max_length
