"""Run the real main() of scripts/train_joint_server.py end to end on CPU, with
training swapped for a tiny random model and data loading for a few sentences
per language, so the tagging, pooling, per-language selection groups and
per-language scoring are checked before they cost GPU time."""

import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import pytest
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from afrinorm.data.afriadr import AfriADRExample
from afrinorm.models.byt5 import DEFAULT_MODEL_NAME

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
DATA = {
    "yor": [AfriADRExample(text="Sugbon", target="Ṣùgbọ́n"),
            AfriADRExample(text="Bawo ni", target="Báwo ni")],
    "bbj": [AfriADRExample(text="be ne", target="bə́ nə́"),
            AfriADRExample(text="ku", target="kú"),
            AfriADRExample(text="pu", target="pú")],
}


def load_script():
    spec = importlib.util.spec_from_file_location("train_joint_server",
                                                  SCRIPTS / "train_joint_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tiny():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
    config = T5Config(vocab_size=tokenizer.vocab_size, d_model=16, d_ff=32, num_layers=2,
                      num_decoder_layers=2, num_heads=2, d_kv=8, decoder_start_token_id=0)
    return T5ForConditionalGeneration(config).eval(), tokenizer


@pytest.fixture
def joint(monkeypatch, tiny):
    module = load_script()
    calls = []

    def train_byt5(config, train, val):
        calls.append({"config": config, "train": train, "val": val})
        final = Path(config.output_dir) / config.lang / "final"
        final.mkdir(parents=True)
        (final / "model.safetensors").write_text("weights")
        return tiny[0], tiny[1], final

    monkeypatch.setattr(module, "train_byt5", train_byt5)
    monkeypatch.setattr(module, "load_split", lambda lang, split: list(DATA[lang]))
    return module, calls


def run(module, monkeypatch, tmp_path, *extra):
    out = tmp_path / "out" / "result.json"
    monkeypatch.setattr(sys, "argv", ["x", "--languages", "yor,bbj", "--output", str(out),
                                      "--work-dir", str(tmp_path / "scratch"), *extra])
    module.main()
    return json.loads(out.read_text(encoding="utf-8"))


def skeleton(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def test_inputs_are_tagged_targets_are_not_and_validation_groups_follow_languages(
        joint, monkeypatch, tmp_path):
    module, calls = joint
    run(module, monkeypatch, tmp_path, "--seeds", "42")
    call = calls[0]
    assert [ex.text for ex in call["train"]] == [
        "<yor> Sugbon", "<yor> Bawo ni", "<bbj> be ne", "<bbj> ku", "<bbj> pu"]
    assert [ex.target for ex in call["train"]] == [ex.target for ex in DATA["yor"] + DATA["bbj"]]
    assert call["config"].eval_group_sizes == (2, 3)
    assert call["config"].metric_for_best_model == "cer"
    assert call["config"].seed == 42
    assert call["config"].num_train_epochs == 5


def test_each_language_is_scored_on_its_untagged_input(joint, monkeypatch, tmp_path):
    module, _ = joint
    result = run(module, monkeypatch, tmp_path, "--seeds", "42,43",
                 "--predictions-dir", str(tmp_path / "preds"),
                 "--keep-checkpoint-dir", str(tmp_path / "keep"))
    assert result["errors"] == {}
    assert sorted(result["summary"]) == ["bbj", "joint", "yor"]
    for lang, examples in DATA.items():
        seeds = result["summary"][lang]["seeds"]
        assert sorted(seeds) == ["42", "43"]
        assert result["summary"][lang]["model"] == "joint"
        assert set(seeds["42"]["scores_unprojected"]) == set(seeds["42"]["scores"])
        rows = [json.loads(line) for line in
                (tmp_path / "preds" / f"{lang}_seed42.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["input"] for r in rows] == [ex.text for ex in examples]
        for row in rows:  # projection onto the untagged input: no tag, same base letters
            assert skeleton(row["hypothesis"]) == skeleton(row["input"])
    joint_info = result["summary"]["joint"]
    assert joint_info["tag_format"] == "<{lang}> "
    assert joint_info["n_train_pooled"] == 5
    assert joint_info["seeds"]["42"]["checkpoint"] == str(tmp_path / "keep" / "joint_seed42")
    assert (tmp_path / "keep" / "joint_seed43" / "model.safetensors").exists()


def test_a_scoring_failure_records_no_partial_seed(joint, monkeypatch, tmp_path):
    module, _ = joint
    real_score = module.score_language

    def score(model, tokenizer, lang, *rest):
        if lang == "bbj":
            raise RuntimeError("decoding failed")
        return real_score(model, tokenizer, lang, *rest)

    monkeypatch.setattr(module, "score_language", score)
    result = run(module, monkeypatch, tmp_path, "--seeds", "42")
    assert "joint_seed42" in result["errors"]
    assert "yor" not in result["summary"]  # scored first, but not recorded for a failed seed
    assert result["summary"]["joint"]["seeds"] == {}
    assert (tmp_path / "scratch" / "joint_seed42" / "final").exists()  # kept for a re-score


def test_without_keep_the_scored_checkpoint_is_deleted_and_a_rerun_resumes(
        joint, monkeypatch, tmp_path):
    module, calls = joint
    run(module, monkeypatch, tmp_path, "--seeds", "42")
    assert not (tmp_path / "scratch" / "joint_seed42" / "final").exists()
    run(module, monkeypatch, tmp_path, "--seeds", "42,43")
    assert [c["config"].seed for c in calls] == [42, 43]  # 42 was not trained again
