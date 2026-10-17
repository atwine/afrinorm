"""Tests for the prediction-saving and checkpoint-keeping helpers in
scripts/_server_run_harness.py, used by the server training scripts when the
GPU runner asks for predictions (#20, #21) or checkpoints (#26)."""

import json
import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from _server_run_harness import (
    keep_checkpoint,
    predict_with_and_without_projection,
    save_predictions,
)

from afrinorm.models.byt5 import DEFAULT_MODEL_NAME, generate_predictions, project_to_skeleton


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)


@pytest.fixture(scope="module")
def tiny_model(tokenizer):
    config = T5Config(vocab_size=tokenizer.vocab_size, d_model=16, d_ff=32, num_layers=2,
                      num_decoder_layers=2, num_heads=2, d_kv=8, decoder_start_token_id=0)
    return T5ForConditionalGeneration(config).eval()


TEXTS = ["Sugbon", "Mama o gbagbo", "Bawo ni"]


def test_projected_view_is_exactly_what_the_default_path_scores(tiny_model, tokenizer):
    projected, raw = predict_with_and_without_projection(tiny_model, tokenizer, TEXTS)
    assert projected == generate_predictions(tiny_model, tokenizer, TEXTS)
    assert raw == generate_predictions(tiny_model, tokenizer, TEXTS, enforce_skeleton=False)
    assert projected == [project_to_skeleton(t, r) for t, r in zip(TEXTS, raw)]


def test_save_predictions_writes_one_json_line_per_sentence(tmp_path):
    path = save_predictions(tmp_path / "preds", "yor_seed45", ["Sugbon", "Bawo"],
                            ["Ṣùgbọ́n", "Báwo"], ["Ṣugbọn", "Bawo"], ["Ṣugbọnx", "Bawo"])
    assert path == tmp_path / "preds" / "yor_seed45.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"input": "Sugbon", "reference": "Ṣùgbọ́n", "hypothesis": "Ṣugbọn",
         "hypothesis_unprojected": "Ṣugbọnx"},
        {"input": "Bawo", "reference": "Báwo", "hypothesis": "Bawo",
         "hypothesis_unprojected": "Bawo"},
    ]


def test_keep_checkpoint_moves_the_final_dir_out_of_scratch(tmp_path):
    final = tmp_path / "scratch" / "yor_seed45" / "final"
    final.mkdir(parents=True)
    (final / "model.safetensors").write_text("weights")
    kept = keep_checkpoint(final, tmp_path / "keep", "yor_seed45")
    assert kept == tmp_path / "keep" / "yor_seed45"
    assert (kept / "model.safetensors").read_text() == "weights"
    assert not final.exists()


def test_keep_checkpoint_never_overwrites_an_earlier_one(tmp_path):
    (tmp_path / "keep" / "yor_seed45").mkdir(parents=True)
    final = tmp_path / "final"
    final.mkdir()
    with pytest.raises(FileExistsError):
        keep_checkpoint(final, tmp_path / "keep", "yor_seed45")
    assert final.exists()
