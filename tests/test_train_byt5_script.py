"""scripts/train_byt5.py is the one-line training command the README shows, so it must
select the best checkpoint the way the published results did: by validation CER, not loss.
Runs the real main() on CPU with training swapped for a tiny random model."""

import sys

import pytest

from tests.test_server_scripts_wiring import fake_training, load_script, tiny  # noqa: F401


@pytest.mark.parametrize(("extra_args", "expected"), [
    ([], "cer"),
    (["--select-by", "der"], "der"),
    (["--select-by", "loss"], "loss"),
])
def test_checkpoint_selection_metric(tmp_path, monkeypatch, tiny, extra_args, expected):  # noqa: F811
    module = load_script("train_byt5")
    seen = []
    fake_training(module, monkeypatch, tiny, seen)
    monkeypatch.setattr(sys, "argv", [
        "x", "--lang", "yor", "--output-dir", str(tmp_path), *extra_args])
    module.main()
    assert [config.metric_for_best_model for config in seen] == [expected]
