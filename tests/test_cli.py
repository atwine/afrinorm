"""Tests for the user-facing CLI without loading a real trained checkpoint."""

from __future__ import annotations

from typer.testing import CliRunner

from afrinorm import cli

runner = CliRunner()


def test_restore_prints_one_prediction_per_input_line(tmp_path, monkeypatch):
    input_path = tmp_path / "input.txt"
    input_path.write_text("Sugbon\nBawo\n", encoding="utf-8")
    model = object()
    tokenizer = object()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda **kwargs: (model, tokenizer))

    def fake_generate_predictions(received_model, received_tokenizer, texts):
        assert received_model is model
        assert received_tokenizer is tokenizer
        assert texts == ["Sugbon", "Bawo"]
        return ["Ṣùgbọ́n", "Báwo"]

    monkeypatch.setattr(cli, "generate_predictions", fake_generate_predictions)

    result = runner.invoke(
        cli.app,
        ["restore", "--lang", "yor", "--checkpoint", "local/yor-checkpoint", str(input_path)],
    )

    assert result.exit_code == 0
    assert result.stdout == "Ṣùgbọ́n\nBáwo\n"


def test_restore_rejects_an_unsupported_language(tmp_path):
    input_path = tmp_path / "input.txt"
    input_path.write_text("Sugbon\n", encoding="utf-8")

    result = runner.invoke(cli.app, ["restore", "--lang", "lug", str(input_path)])

    assert result.exit_code != 0
    error_text = " ".join(result.output.split())
    assert "Unsupported language code 'lug'" in error_text
    assert "choose one of:" in error_text
    for language in ("bbj", "fon", "ibo", "wol", "yor"):
        assert language in error_text


def test_restore_warns_when_no_fine_tuned_checkpoint_is_supplied(tmp_path, monkeypatch):
    input_path = tmp_path / "input.txt"
    input_path.write_text("Sugbon\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda **kwargs: (object(), object()))
    monkeypatch.setattr(cli, "generate_predictions", lambda *args: ["Ṣùgbọ́n"])

    result = runner.invoke(cli.app, ["restore", "--lang", "yor", str(input_path)])

    assert result.exit_code == 0
    assert "WARNING: no --checkpoint was supplied" in result.output
    assert "un-fine-tuned base model" in result.output
