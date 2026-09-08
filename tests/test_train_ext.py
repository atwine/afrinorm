"""Unit tests for the pure per-language hyperparameter logic in
scripts/kaggle/train_ext/train_ext.py (T12) -- testable without any real
training or Kaggle run.
"""

import sys
from pathlib import Path

# The script lives under scripts/, not src/, so it isn't on the package path --
# same pattern tests/test_validation_diagnostics.py (T7), tests/
# test_reproduce_ayoola_yad.py (T8c), and tests/test_train_3seed.py (T9) use
# for their Kaggle scripts.
_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "kaggle" / "train_ext"
sys.path.insert(0, str(_SCRIPT_DIR))

from train_ext import LANGUAGES_TO_TRAIN, _config_for


def test_ewe_gets_the_t12_overrides():
    config = _config_for("ewe")
    assert config["num_train_epochs"] == 10
    assert config["metric_for_best_model"] == "cer"


def test_twi_and_bam_keep_the_original_phase2_settings():
    # Regression check: adding ewe's override must not leak into the two
    # languages that already have final numbers (results/train_ext.json) and
    # whose real bottleneck is their data source, not training (see T11).
    for lang in ("twi", "bam"):
        config = _config_for(lang)
        assert config["num_train_epochs"] == 5
        assert config["metric_for_best_model"] == "loss"


def test_unknown_language_gets_the_shared_defaults_not_ewes_overrides():
    config = _config_for("some-future-language")
    assert config["num_train_epochs"] == 5
    assert config["metric_for_best_model"] == "loss"


def test_config_for_always_includes_both_batch_size_fields():
    for lang in ("ewe", "twi", "bam"):
        config = _config_for(lang)
        assert config["per_device_train_batch_size"] == 4
        assert config["per_device_eval_batch_size"] == 4


def test_languages_to_train_defaults_to_ewe_only():
    # T12's re-run is scoped to ewe -- twi/bam already have final numbers and
    # don't need re-running. A regression here would silently re-train (and
    # re-spend GPU time on) languages that don't need it.
    assert LANGUAGES_TO_TRAIN == ("ewe",)
