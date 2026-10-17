"""T9 3-seed reruns, adapted for a directly-accessible GPU server instead of
Kaggle (see scripts/kaggle/train_3seed/train_3seed.py -- same training logic,
same CER-based checkpoint selection, same aggregation; only the environment
assumptions differ).

Why a separate script instead of reusing the Kaggle one directly: that
script's first step mounts and pip-installs the code from a Kaggle Dataset
under /kaggle/input, which doesn't exist here. This script instead assumes
it's being run from a clone of this repo, exactly like scripts/train_byt5.py
already does (sys.path insert -- no install step needed).

Before first use, install the exact torch/transformers/accelerate versions
bbj's real Kaggle run trained against -- a plain `pip install -e .` alone can
resolve to whatever's newest on PyPI, which caused two real, silent bugs on a
fresh server venv (see scripts/server_requirements_pin.txt for the details
and the pinned versions):

    pip install -e .
    pip install -r scripts/server_requirements_pin.txt --index-url https://download.pytorch.org/whl/cu128

Typical use, from the repo root, on the idle GPU (check `nvidia-smi` first
and pick whichever index is actually free):

    CUDA_VISIBLE_DEVICES=1 python scripts/train_3seed_server.py \\
        --languages fon --output results/train_3seed_server/fon.json

    CUDA_VISIBLE_DEVICES=1 python scripts/train_3seed_server.py \\
        --languages ibo,wol,yor --output results/train_3seed_server/rest.json

Run inside tmux/screen or with nohup -- a long training run dying because an
SSH session dropped is a real, common failure mode on shared servers, not a
hypothetical one.

Batch size defaults to 8 (bbj's original, proven setting on Kaggle's T4) --
NOT the 4 that scripts/kaggle/train_3seed/train_3seed.py was reduced to after
fon's CUDA OOM there. That reduction was a T4-memory-constrained workaround
(16GB), not a scientific choice; an 80GB A100 has no such constraint, so this
script restores the original setting rather than carrying the workaround
somewhere it isn't needed. Override with --train-batch-size /
--eval-batch-size if a specific server GPU still turns out to need less.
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
    keep_checkpoint,
    predict_with_and_without_projection,
    save_predictions,
    write_results_and_cleanup,
)

from afrinorm.data.afriadr import LANGUAGES, load_split
from afrinorm.eval.metrics import evaluate_all
from afrinorm.models.byt5 import (
    TrainConfig,
    aggregate_seed_results,
    cleanup_intermediate_checkpoints,
    generate_predictions,
    train_byt5,
)

NUM_EPOCHS = 5
METRIC_FOR_BEST_MODEL = "cer"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--languages", default="all",
        help="Comma-separated AfriADR language codes, or 'all' for all 5 (default: all).",
    )
    parser.add_argument(
        "--seeds", default="42,43,44",
        help="Comma-separated seeds (default: 42,43,44, matching Kaggle T9).",
    )
    parser.add_argument("--output", required=True, help="Path to write the results JSON.")
    parser.add_argument("--work-dir", default="server_runs/train_3seed",
                         help="Scratch dir for checkpoints (deleted per-seed after scoring).")
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=None,
                         help="Override NUM_EPOCHS (default: 5). Smoke-test use only "
                              "-- a real T9 run should use the real default.")
    parser.add_argument("--max-train-samples", type=int, default=None,
                         help="Cap training examples per language. Smoke-test use only.")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                         help="Cap validation examples per language. Smoke-test use only.")
    parser.add_argument("--max-test-samples", type=int, default=None,
                         help="Cap held-out test examples per language. Smoke-test use only.")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                         help="Save per-sentence test predictions (with and without skeleton "
                              "projection) as <lang>_seed<seed>.jsonl here, and also score the "
                              "unprojected output. Scores of the default path are unchanged.")
    parser.add_argument("--keep-checkpoint-dir", type=Path, default=None,
                         help="Move each scored checkpoint to <dir>/<lang>_seed<seed> instead "
                              "of deleting it.")
    args = parser.parse_args()

    languages = list(LANGUAGES) if args.languages == "all" else [s.strip() for s in args.languages.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    output_path = Path(args.output)
    work_dir = Path(args.work_dir)
    epochs = args.epochs if args.epochs is not None else NUM_EPOCHS

    print("=" * 60)
    print("AfriNorm T9: 3-seed reruns, CER-selected checkpoints (server GPU)")
    print("=" * 60)
    print(f"languages={languages}  seeds={seeds}  epochs={epochs}")
    print(f"train_batch_size={args.train_batch_size}  eval_batch_size={args.eval_batch_size}")
    if args.max_train_samples or args.max_eval_samples or args.max_test_samples:
        print(f"SMOKE TEST MODE: max_train_samples={args.max_train_samples} "
              f"max_eval_samples={args.max_eval_samples} max_test_samples={args.max_test_samples}")

    summary: dict[str, dict] = {}
    errors: dict[str, str] = {}
    if output_path.exists():
        # Resume support: a prior partial run on this same --output is kept,
        # not clobbered -- real risk on a long multi-language run over SSH.
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        summary = prior.get("summary", {})
        errors = prior.get("errors", {})
        print(f"Resuming: found existing {output_path} with {list(summary)} already present.")

    for lang in languages:
        print("\n" + "=" * 60)
        print(f"Language: {lang}")
        print("=" * 60)
        try:
            train_examples = load_split(lang, "train")
            val_examples = load_split(lang, "validation")
            test_examples = load_split(lang, "test")
            if args.max_train_samples is not None:
                train_examples = train_examples[: args.max_train_samples]
            if args.max_eval_samples is not None:
                val_examples = val_examples[: args.max_eval_samples]
            if args.max_test_samples is not None:
                test_examples = test_examples[: args.max_test_samples]
            print(f"  train={len(train_examples)} validation={len(val_examples)} "
                  f"test={len(test_examples)}")
        except Exception as exc:  # noqa: BLE001 -- one language's data-loading
            # failure must not lose any other language's results.
            errors[lang] = f"data loading failed: {type(exc).__name__}: {exc}"
            print(f"  WARNING: {lang} data loading failed, skipping this "
                  f"language entirely: {errors[lang]}")
            continue

        refs = [ex.target for ex in test_examples]
        texts = [ex.text for ex in test_examples]
        per_seed_results: dict[str, dict] = summary.get(lang, {}).get("seeds", {})
        # .get("scores") not [v["scores"]] (code review finding): a resumed
        # --output file from an incompatible schema or a hand-salvaged
        # partial write shouldn't crash the whole run before any language
        # even starts -- skip and warn about a malformed entry instead.
        per_seed_scores: list[dict[str, float]] = []
        for seed_key, seed_entry in per_seed_results.items():
            if "scores" in seed_entry:
                per_seed_scores.append(seed_entry["scores"])
            else:
                print(f"  WARNING: resumed entry {lang!r} seed {seed_key!r} has no "
                      f"'scores' field, ignoring it (malformed --output file?).")

        for seed in seeds:
            if str(seed) in per_seed_results:
                print(f"\n  --- {lang}, seed={seed}: already in {output_path}, skipping ---")
                continue

            seed_start = time.time()
            error_key = f"{lang}_seed{seed}"
            print(f"\n  --- {lang}, seed={seed} ---")
            checkpoint_dir = None
            scored = False
            try:
                config = TrainConfig(
                    lang=f"{lang}_seed{seed}",
                    output_dir=str(work_dir),
                    num_train_epochs=epochs,
                    per_device_train_batch_size=args.train_batch_size,
                    per_device_eval_batch_size=args.eval_batch_size,
                    seed=seed,
                    metric_for_best_model=METRIC_FOR_BEST_MODEL,
                )
                model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)

                for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                    print(f"    Removed intermediate checkpoint {removed} (redundant with final/).")

                print(f"    Generating predictions on {len(test_examples)} test examples ...")
                extra: dict = {}
                if args.predictions_dir is None:
                    hyps = generate_predictions(model, tokenizer, texts)
                else:
                    hyps, raw = predict_with_and_without_projection(model, tokenizer, texts)
                    extra["scores_unprojected"] = evaluate_all(refs, raw)
                    extra["predictions_file"] = str(save_predictions(
                        args.predictions_dir, f"{lang}_seed{seed}", texts, refs, hyps, raw))
                scores = evaluate_all(refs, hyps)
                elapsed_minutes = (time.time() - seed_start) / 60
                for metric, value in scores.items():
                    print(f"      {metric}: {value:.4f}")
                print(f"    elapsed={elapsed_minutes:.1f}min")

                if args.keep_checkpoint_dir is not None:
                    extra["checkpoint"] = str(keep_checkpoint(
                        checkpoint_dir, args.keep_checkpoint_dir, f"{lang}_seed{seed}"))
                    checkpoint_dir = None  # moved, so the cleanup below has nothing to delete

                per_seed_results[str(seed)] = {
                    "seed": seed,
                    "elapsed_minutes": elapsed_minutes,
                    "scores": scores,
                    **extra,
                }
                per_seed_scores.append(scores)
                scored = True

            except Exception as exc:  # noqa: BLE001 -- one seed's failure must
                # not lose the other seeds for this language, or any other
                # language's results.
                errors[error_key] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                print(f"    WARNING: {error_key} failed, continuing with "
                      f"remaining seeds/languages: {type(exc).__name__}: {exc}")

            lang_summary = {
                "lang": lang,
                "n_train": len(train_examples),
                "n_validation": len(val_examples),
                "n_test": len(test_examples),
                "epochs": epochs,
                "metric_for_best_model": METRIC_FOR_BEST_MODEL,
                "seeds_requested": seeds,
                "seeds": per_seed_results,
            }
            if per_seed_scores:
                lang_summary["aggregated"] = aggregate_seed_results(per_seed_scores)
            summary[lang] = lang_summary

            write_results_and_cleanup(output_path, summary, errors, checkpoint_dir, scored)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
