"""Run the real main() of the two server training scripts end to end on CPU,
with training swapped for a tiny random model and data loading for three
sentences -- so the wiring of --predictions-dir, --keep-checkpoint-dir and
--epochs is checked before it costs GPU time, and so is the default path
those flags must leave unchanged."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from afrinorm.data.afriadr import AfriADRExample
from afrinorm.models.byt5 import DEFAULT_MODEL_NAME

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
EXAMPLES = [AfriADRExample(text="Sugbon", target="Ṣùgbọ́n"),
            AfriADRExample(text="Mama o gbagbo", target="Màmá ò gbàgbọ́"),
            AfriADRExample(text="Bawo ni", target="Báwo ni")]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tiny():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
    config = T5Config(vocab_size=tokenizer.vocab_size, d_model=16, d_ff=32, num_layers=2,
                      num_decoder_layers=2, num_heads=2, d_kv=8, decoder_start_token_id=0)
    return T5ForConditionalGeneration(config).eval(), tokenizer


def fake_training(module, monkeypatch, tiny, seen_configs):
    def train_byt5(config, train, val):
        seen_configs.append(config)
        final = Path(config.output_dir) / config.lang / "final"
        final.mkdir(parents=True)
        (final / "model.safetensors").write_text("weights")
        return tiny[0], tiny[1], final

    monkeypatch.setattr(module, "train_byt5", train_byt5)
    monkeypatch.setattr(module, "load_split", lambda lang, split: list(EXAMPLES))


def test_3seed_saves_predictions_and_keeps_checkpoints(tmp_path, monkeypatch, tiny):
    module = load_script("train_3seed_server")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    out = tmp_path / "out" / "result.json"
    monkeypatch.setattr(sys, "argv", [
        "x", "--languages", "yor", "--seeds", "45,46", "--output", str(out),
        "--work-dir", str(tmp_path / "scratch"), "--predictions-dir", str(tmp_path / "preds"),
        "--keep-checkpoint-dir", str(tmp_path / "keep")])
    module.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["errors"] == {}
    seeds = result["summary"]["yor"]["seeds"]
    assert sorted(seeds) == ["45", "46"]
    for seed in ("45", "46"):
        entry = seeds[seed]
        assert set(entry["scores_unprojected"]) == set(entry["scores"])
        assert entry["predictions_file"] == str(tmp_path / "preds" / f"yor_seed{seed}.jsonl")
        assert entry["checkpoint"] == str(tmp_path / "keep" / f"yor_seed{seed}")
        assert (tmp_path / "keep" / f"yor_seed{seed}" / "model.safetensors").exists()
        rows = (tmp_path / "preds" / f"yor_seed{seed}.jsonl").read_text(encoding="utf-8")
        assert len(rows.splitlines()) == 3
    assert [c.seed for c in seen] == [45, 46]


def test_3seed_default_path_is_unchanged(tmp_path, monkeypatch, tiny):
    module = load_script("train_3seed_server")
    fake_training(module, monkeypatch, tiny, [])
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["x", "--languages", "yor", "--seeds", "45",
                                      "--output", str(out), "--work-dir", str(tmp_path / "scratch")])
    module.main()
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]["yor"]
    entry = summary["seeds"]["45"]
    assert set(entry) == {"seed", "elapsed_minutes", "scores"}
    assert "model_name" not in summary
    assert not (tmp_path / "scratch" / "yor_seed45" / "final").exists()


def test_3seed_model_name_reaches_training_and_the_results(tmp_path, monkeypatch, tiny):
    module = load_script("train_3seed_server")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["x", "--languages", "yor", "--seeds", "42", "--output",
                                      str(out), "--work-dir", str(tmp_path / "scratch"),
                                      "--model-name", "google/byt5-base"])
    module.main()
    assert seen[0].model_name == "google/byt5-base"
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["yor"]["model_name"] == "google/byt5-base"


def test_ext_seed_reaches_training_and_the_results(tmp_path, monkeypatch, tiny):
    module = load_script("train_ext_server")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    out = tmp_path / "ewe.json"
    monkeypatch.setattr(sys, "argv", ["x", "--languages", "ewe", "--seed", "43", "--output",
                                      str(out), "--work-dir", str(tmp_path / "s")])
    module.main()
    assert seen[0].seed == 43
    assert seen[0].num_train_epochs == 10
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["ewe"]["seed"] == 43


def test_ext_epochs_override_beats_ewes_hardcoded_ten(tmp_path, monkeypatch, tiny):
    module = load_script("train_ext_server")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    out = tmp_path / "ewe.json"
    monkeypatch.setattr(sys, "argv", [
        "x", "--languages", "ewe", "--epochs", "5", "--output", str(out),
        "--work-dir", str(tmp_path / "scratch"), "--predictions-dir", str(tmp_path / "preds")])
    module.main()
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]["ewe"]
    assert seen[0].num_train_epochs == 5
    assert seen[0].metric_for_best_model == "cer"
    assert summary["epochs"] == 5
    assert set(summary["after_unprojected"]) == set(summary["after"])
    assert summary["predictions_file"] == str(tmp_path / "preds" / "ewe.jsonl")


def test_ext_without_epochs_keeps_ewes_ten(tmp_path, monkeypatch, tiny):
    module = load_script("train_ext_server")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    monkeypatch.setattr(sys, "argv", ["x", "--languages", "ewe", "--output",
                                      str(tmp_path / "ewe.json"), "--work-dir", str(tmp_path / "s")])
    module.main()
    assert seen[0].num_train_epochs == 10
    assert seen[0].seed == 42
    assert "seed" not in json.loads((tmp_path / "ewe.json").read_text(encoding="utf-8"))["summary"]["ewe"]
