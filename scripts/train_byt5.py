"""Phase 1: fine-tune ByT5 on one AfriADR language and evaluate it with the
real eval harness (not just training loss).

Run from the repo root with the project venv active:
    python scripts/train_byt5.py --lang yor

For a fast local smoke run (a couple of examples, one epoch, proves the
pipeline runs end-to-end without waiting for a real result):
    python scripts/train_byt5.py --lang yor --max-train-samples 4 --max-eval-samples 4 --epochs 1

A full run wants a GPU. The published multi-seed runs used
scripts/train_3seed_server.py, which shares this code and the same CER-based
checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from afrinorm.data.afriadr import LANGUAGES, load_split
from afrinorm.eval.metrics import evaluate_all
from afrinorm.models.byt5 import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    TrainConfig,
    generate_predictions,
    train_byt5,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=LANGUAGES)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None,
                         help="Cap on the held-out test set used for final evaluation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-by", choices=("cer", "der", "loss"), default="cer",
                        help="Validation metric that picks the saved checkpoint. 'cer' matches "
                             "the published results; 'loss' is the older behaviour.")
    args = parser.parse_args()

    print(f"Loading AfriADR splits for '{args.lang}' ...")
    train_examples = load_split(args.lang, "train")
    val_examples = load_split(args.lang, "validation")
    test_examples = load_split(args.lang, "test")
    if args.max_test_samples is not None:
        test_examples = test_examples[: args.max_test_samples]
    print(f"  train={len(train_examples)} validation={len(val_examples)} "
          f"test={len(test_examples)} (test capped at {len(test_examples)} for this run)")

    config = TrainConfig(
        lang=args.lang,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        metric_for_best_model=args.select_by,
    )

    print(f"Training {config.model_name} on '{args.lang}' "
          f"({config.max_train_samples or len(train_examples)} train examples, "
          f"{config.num_train_epochs} epochs) ...")
    model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
    print(f"Trained. Best checkpoint: {checkpoint_dir}")

    print(f"Generating predictions on {len(test_examples)} held-out test examples ...")
    hypotheses = generate_predictions(
        model, tokenizer, [ex.text for ex in test_examples], max_length=config.max_length
    )
    references = [ex.target for ex in test_examples]

    print("Scoring with the real eval harness ...")
    scores = evaluate_all(references, hypotheses)
    for metric, value in scores.items():
        print(f"  {metric}: {value:.4f}")

    results_path = Path(config.output_dir) / args.lang / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(
            {
                "lang": args.lang,
                "model_name": config.model_name,
                "n_train": config.max_train_samples or len(train_examples),
                "n_test": len(test_examples),
                "epochs": config.num_train_epochs,
                "scores": scores,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {results_path}")


if __name__ == "__main__":
    main()
