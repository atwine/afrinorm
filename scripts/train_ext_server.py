"""T14 (ewe training improvement), adapted for a directly-accessible GPU
server instead of Kaggle -- see scripts/kaggle/train_ext/train_ext.py for the
original (same training logic, same LANGUAGE_OVERRIDES/_config_for(lang)
mechanism, same epoch-count justification for `ewe`; only the environment
assumptions differ, same adaptation train_3seed_server.py already made for
T9). This script's real run was written and merged weeks ago but never
actually executed -- it kept queuing behind T9 on Kaggle and never got its
turn before T9 itself got blocked. Running it is what T14 has been waiting on.

Batch size defaults to 8 (train_all.py's original proven value) -- NOT the 4
scripts/kaggle/train_ext/train_ext.py was reduced to after twi/bam's CUDA OOM
on Kaggle's 16GB T4 (same class of workaround as train_3seed.py's, same
reasoning: not needed on an 80GB A100).

Usage, from the repo root (same venv/pins as scripts/train_3seed_server.py --
see scripts/server_requirements_pin.txt):

    CUDA_VISIBLE_DEVICES=1 python scripts/train_ext_server.py \\
        --output results/train_ext_server/ewe.json

twi/bam are deliberately not this script's default -- they already have final
numbers (results/train_ext.json) and their real bottleneck is their data
source being almost entirely already-undiacritized (T13, still blocked on
the Bamadaba licensing question), which neither more epochs nor a different
selection metric can fix. Pass --languages twi,bam,ewe explicitly if a future
run needs all three again (e.g. after T13 lands a better bam/twi source).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from _server_run_harness import (
    predict_with_and_without_projection,
    save_predictions,
    write_results_and_cleanup,
)

from afrinorm.data.mafand_mt import load_split
from afrinorm.eval.metrics import evaluate_all
from afrinorm.models.byt5 import (
    TrainConfig,
    cleanup_intermediate_checkpoints,
    generate_predictions,
    train_byt5,
)

N_SAMPLE_PREDICTIONS = 5

# Same per-language override mechanism and ewe-specific values as
# scripts/kaggle/train_ext/train_ext.py -- see that script's module docstring
# for the full epoch-count derivation. twi/bam intentionally untouched.
LANGUAGE_OVERRIDES: dict[str, dict] = {
    "ewe": {"num_train_epochs": 10, "metric_for_best_model": "cer"},
}


def _config_for(lang: str, default_epochs: float, batch_size: int) -> dict:
    config = {
        "num_train_epochs": default_epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "metric_for_best_model": "loss",
    }
    config.update(LANGUAGE_OVERRIDES.get(lang, {}))
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", default="ewe",
                         help="Comma-separated language codes (default: ewe -- see module docstring).")
    parser.add_argument("--output", required=True, help="Path to write the results JSON.")
    parser.add_argument("--work-dir", default="server_runs/train_ext",
                         help="Scratch dir for checkpoints (deleted after scoring).")
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--default-epochs", type=float, default=5.0,
                         help="Epochs for any language NOT in LANGUAGE_OVERRIDES (default: 5).")
    parser.add_argument("--max-train-samples", type=int, default=None,
                         help="Cap training examples. Smoke-test use only.")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                         help="Cap dev examples. Smoke-test use only.")
    parser.add_argument("--max-test-samples", type=int, default=None,
                         help="Cap held-out test examples. Smoke-test use only.")
    parser.add_argument("--epochs", type=float, default=None,
                         help="Epochs for every language, overriding LANGUAGE_OVERRIDES too "
                              "(e.g. ewe's 10). Default: per-language config.")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                         help="Save per-sentence test predictions (with and without skeleton "
                              "projection) as <lang>.jsonl here, and also score the unprojected "
                              "output. Scores of the default path are unchanged.")
    args = parser.parse_args()

    languages = [s.strip() for s in args.languages.split(",") if s.strip()]
    output_path = Path(args.output)
    work_dir = Path(args.work_dir)

    print("=" * 60)
    print("AfriNorm T14: ewe training improvement (server GPU)")
    print("=" * 60)
    print(f"languages={languages}  train_batch_size={args.train_batch_size}")

    summary: dict[str, dict] = {}
    errors: dict[str, str] = {}
    if output_path.exists():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        summary = prior.get("summary", {})
        errors = prior.get("errors", {})
        print(f"Resuming: found existing {output_path} with {list(summary)} already present.")

    for lang in languages:
        if lang in summary:
            print(f"\n{lang}: already in {output_path}, skipping.")
            continue

        lang_start = time.time()
        print("\n" + "=" * 60)
        print(f"Language: {lang}")
        print("=" * 60)
        checkpoint_dir = None
        scored = False
        try:
            train_examples = load_split(lang, "train")
            val_examples = load_split(lang, "dev")
            test_examples = load_split(lang, "test")
            if args.max_train_samples is not None:
                train_examples = train_examples[: args.max_train_samples]
            if args.max_eval_samples is not None:
                val_examples = val_examples[: args.max_eval_samples]
            if args.max_test_samples is not None:
                test_examples = test_examples[: args.max_test_samples]
            print(f"  train={len(train_examples)} dev={len(val_examples)} test={len(test_examples)}")

            refs = [ex.target for ex in test_examples]
            texts = [ex.text for ex in test_examples]

            print("  Scoring no-op baseline on the test set ...")
            before_scores = evaluate_all(refs, texts)
            for metric, value in before_scores.items():
                print(f"    {metric}: {value:.4f}")

            lang_config = _config_for(lang, args.default_epochs, args.train_batch_size)
            if args.epochs is not None:
                lang_config["num_train_epochs"] = args.epochs
            print(f"  Fine-tuning google/byt5-small: {lang_config['num_train_epochs']} epochs, "
                  f"batch size {lang_config['per_device_train_batch_size']}, "
                  f"metric_for_best_model={lang_config['metric_for_best_model']!r} ...")
            config = TrainConfig(
                lang=lang,
                output_dir=str(work_dir),
                num_train_epochs=lang_config["num_train_epochs"],
                per_device_train_batch_size=lang_config["per_device_train_batch_size"],
                per_device_eval_batch_size=lang_config["per_device_eval_batch_size"],
                metric_for_best_model=lang_config["metric_for_best_model"],
            )
            model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
            print(f"  Trained. Checkpoint at {checkpoint_dir}.")

            for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                print(f"  Removed intermediate checkpoint {removed} (redundant with final/).")

            print(f"  Generating predictions on {len(test_examples)} test examples ...")
            extra: dict = {}
            if args.predictions_dir is None:
                hyps = generate_predictions(model, tokenizer, texts)
            else:
                hyps, raw = predict_with_and_without_projection(model, tokenizer, texts)
                extra["after_unprojected"] = evaluate_all(refs, raw)
                extra["predictions_file"] = str(save_predictions(
                    args.predictions_dir, lang, texts, refs, hyps, raw))
            after_scores = evaluate_all(refs, hyps)
            for metric, value in after_scores.items():
                print(f"    {metric}: {value:.4f}")

            cer_improved = after_scores["cer"] < before_scores["cer"]
            skeleton_stayed_sane = (
                after_scores["skeleton_violation_rate"]
                <= before_scores["skeleton_violation_rate"] + 0.1
            )
            elapsed_minutes = (time.time() - lang_start) / 60
            print(f"  cer_improved={cer_improved} skeleton_stayed_sane={skeleton_stayed_sane} "
                  f"elapsed={elapsed_minutes:.1f}min")

            n_samples = min(N_SAMPLE_PREDICTIONS, len(test_examples))
            print(f"  Sample predictions (first {n_samples}):")
            for i in range(n_samples):
                print(f"    [{i}] input:      {texts[i]!r}")
                print(f"         reference:  {refs[i]!r}")
                print(f"         fine-tuned: {hyps[i]!r}")

            summary[lang] = {
                "lang": lang,
                "n_train": len(train_examples),
                "n_dev": len(val_examples),
                "n_test": len(test_examples),
                "epochs": lang_config["num_train_epochs"],
                "batch_size": lang_config["per_device_train_batch_size"],
                "metric_for_best_model": lang_config["metric_for_best_model"],
                "elapsed_minutes": elapsed_minutes,
                "before": before_scores,
                "after": after_scores,
                "cer_improved": cer_improved,
                "skeleton_stayed_sane": skeleton_stayed_sane,
                "sample_predictions": [
                    {"input": texts[i], "reference": refs[i], "fine_tuned": hyps[i]}
                    for i in range(n_samples)
                ],
                **extra,
            }
            scored = True

        except Exception as exc:  # noqa: BLE001 -- one language's failure must
            # not lose the others.
            errors[lang] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"  WARNING: {lang} failed, continuing with remaining languages: "
                  f"{type(exc).__name__}: {exc}")

        write_results_and_cleanup(output_path, summary, errors, checkpoint_dir, scored)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
