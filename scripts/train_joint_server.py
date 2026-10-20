"""Run plan #25: one ByT5-small model trained on all five AfriADR languages at
once, against the five per-language models of scripts/train_3seed_server.py.

Design (each choice made by the user, 2026-10-18; handoff/gpu_runner/decisions.tsv V1):
  * Tag: every input starts with "<lang> " (plain bytes, e.g. "<yor> "). Targets
    are untagged, so the model learns to drop the tag.
  * Data: the five training splits pooled as they are (no up- or down-sampling),
    trained for 5 epochs: the same examples and number of updates as the five
    per-language models combined.
  * Checkpoint selection: CER on each language's validation split, averaged with
    equal weight per language (TrainConfig.eval_group_sizes), so the large
    languages don't choose the checkpoint for the small ones.
  * Scoring: each language's test split separately, with the tagged input
    decoded and the output projected onto the *untagged* input, so scores are
    computed exactly as for the per-language models (Table 2).

The 6-byte tag counts toward the 512-byte input limit. Checked on all splits, it
pushes only fon inputs past the limit that were not already over it: 1 train and
1 validation sentence, no test sentence (results/afriadr_length_audit.json).

Known difference from the per-language models: validation CER for selection is
computed on raw output, as there, so a model that still echoes the "<lang> " tag
early in training pays for it in selection. The saved raw predictions show
whether that happened.

One results entry per language and seed, in the same shape as train_3seed_server.py
(`summary.<lang>.seeds.<seed>.scores`), plus `joint` with the run's shared facts.

Usage, from the repo root (same venv and pins as train_3seed_server.py):
    python scripts/train_joint_server.py --seeds 42 --output out/joint.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _server_run_harness import (
    keep_checkpoint,
    save_predictions,
    write_results_and_cleanup,
)

from afrinorm.data.afriadr import LANGUAGES, AfriADRExample, load_split
from afrinorm.eval.metrics import evaluate_all
from afrinorm.models.byt5 import (
    TrainConfig,
    aggregate_seed_results,
    cleanup_intermediate_checkpoints,
    generate_predictions,
    project_to_skeleton,
    train_byt5,
)

NUM_EPOCHS = 5
METRIC_FOR_BEST_MODEL = "cer"
TAG_FORMAT = "<{lang}> "


def tag(lang: str, text: str) -> str:
    return TAG_FORMAT.format(lang=lang) + text


def tagged(lang: str, examples: list[AfriADRExample]) -> list[AfriADRExample]:
    return [AfriADRExample(text=tag(lang, ex.text), target=ex.target) for ex in examples]


def score_language(model, tokenizer, lang: str, test: list[AfriADRExample],
                   predictions_dir: Path | None, name: str) -> dict:
    """Decode the tagged test inputs once; project onto the untagged input (the scored
    output, as in Table 2) and keep the raw output for the projection on/off view."""
    texts = [ex.text for ex in test]
    refs = [ex.target for ex in test]
    raw = generate_predictions(model, tokenizer, [tag(lang, t) for t in texts],
                               enforce_skeleton=False)
    projected = [project_to_skeleton(text, out) for text, out in zip(texts, raw, strict=True)]
    entry = {"scores": evaluate_all(refs, projected), "scores_unprojected": evaluate_all(refs, raw)}
    if predictions_dir is not None:
        entry["predictions_file"] = str(save_predictions(predictions_dir, name, texts, refs,
                                                         projected, raw))
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", default="all",
                        help="Comma-separated AfriADR language codes, or 'all' (default).")
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds (default: 42).")
    parser.add_argument("--output", required=True, help="Path to write the results JSON.")
    parser.add_argument("--work-dir", default="server_runs/train_joint",
                        help="Scratch dir for checkpoints (deleted after scoring unless kept).")
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=None,
                        help=f"Override the {NUM_EPOCHS} epochs. Smoke-test use only.")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Cap training examples per language. Smoke-test use only.")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                        help="Cap validation examples per language. Smoke-test use only.")
    parser.add_argument("--max-test-samples", type=int, default=None,
                        help="Cap test examples per language. Smoke-test use only.")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="Save per-sentence test predictions as <lang>_seed<seed>.jsonl here.")
    parser.add_argument("--keep-checkpoint-dir", type=Path, default=None,
                        help="Move each seed's checkpoint to <dir>/joint_seed<seed>.")
    args = parser.parse_args()

    languages = list(LANGUAGES) if args.languages == "all" else [
        s.strip() for s in args.languages.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs if args.epochs is not None else NUM_EPOCHS
    output_path, work_dir = Path(args.output), Path(args.work_dir)

    print("=" * 60)
    print("AfriNorm #25: one joint model for all languages (server GPU)")
    print("=" * 60)
    print(f"languages={languages}  seeds={seeds}  epochs={epochs}  tag={TAG_FORMAT!r}")

    summary: dict = {}
    errors: dict = {}
    if output_path.exists():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        summary, errors = prior.get("summary", {}), prior.get("errors", {})
        print(f"Resuming: found existing {output_path}.")

    splits: dict[str, dict[str, list[AfriADRExample]]] = {}
    for lang in languages:
        train, val, test = (load_split(lang, s) for s in ("train", "validation", "test"))
        if args.max_train_samples is not None:
            train = train[: args.max_train_samples]
        if args.max_eval_samples is not None:
            val = val[: args.max_eval_samples]
        if args.max_test_samples is not None:
            test = test[: args.max_test_samples]
        splits[lang] = {"train": train, "validation": val, "test": test}
        print(f"  {lang}: train={len(train)} validation={len(val)} test={len(test)}")

    pooled_train = [ex for lang in languages for ex in tagged(lang, splits[lang]["train"])]
    pooled_val = [ex for lang in languages for ex in tagged(lang, splits[lang]["validation"])]
    group_sizes = tuple(len(splits[lang]["validation"]) for lang in languages)

    summary["joint"] = {
        "languages": languages, "tag_format": TAG_FORMAT, "epochs": epochs,
        "metric_for_best_model": METRIC_FOR_BEST_MODEL,
        "selection": "unweighted mean of per-language validation CER",
        "n_train_pooled": len(pooled_train), "n_validation_pooled": len(pooled_val),
        "seeds": summary.get("joint", {}).get("seeds", {}),
    }

    for seed in seeds:
        if str(seed) in summary["joint"]["seeds"]:
            print(f"\n--- seed={seed}: already in {output_path}, skipping ---")
            continue
        print(f"\n--- joint, seed={seed} ---")
        seed_start = time.time()
        checkpoint_dir = None
        scored = False
        try:
            config = TrainConfig(
                lang=f"joint_seed{seed}", output_dir=str(work_dir), num_train_epochs=epochs,
                per_device_train_batch_size=args.train_batch_size,
                per_device_eval_batch_size=args.eval_batch_size, seed=seed,
                metric_for_best_model=METRIC_FOR_BEST_MODEL, eval_group_sizes=group_sizes)
            model, tokenizer, checkpoint_dir = train_byt5(config, pooled_train, pooled_val)
            train_minutes = (time.time() - seed_start) / 60
            for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                print(f"    Removed intermediate checkpoint {removed} (redundant with final/).")

            # Every language is scored before anything is recorded, so a seed is either
            # complete in the results or absent (and retrained in full on a resume).
            entries = {}
            for lang in languages:
                print(f"    Scoring {lang} on {len(splits[lang]['test'])} test examples ...")
                entries[lang] = score_language(model, tokenizer, lang, splits[lang]["test"],
                                               args.predictions_dir, f"{lang}_seed{seed}")
                for metric, value in entries[lang]["scores"].items():
                    print(f"      {lang} {metric}: {value:.4f}")

            seed_entry = {"seed": seed, "train_minutes": train_minutes,
                          "elapsed_minutes": (time.time() - seed_start) / 60}
            if args.keep_checkpoint_dir is not None:
                seed_entry["checkpoint"] = str(keep_checkpoint(
                    checkpoint_dir, args.keep_checkpoint_dir, f"joint_seed{seed}"))
                checkpoint_dir = None
            for lang, entry in entries.items():
                lang_seeds = summary.get(lang, {}).get("seeds", {})
                lang_seeds[str(seed)] = {"seed": seed, **entry}
                summary[lang] = {
                    "lang": lang, "n_train": len(splits[lang]["train"]),
                    "n_validation": len(splits[lang]["validation"]),
                    "n_test": len(splits[lang]["test"]), "epochs": epochs,
                    "metric_for_best_model": METRIC_FOR_BEST_MODEL, "model": "joint",
                    "seeds_requested": seeds, "seeds": lang_seeds,
                    "aggregated": aggregate_seed_results([s["scores"] for s in lang_seeds.values()]),
                }
            summary["joint"]["seeds"][str(seed)] = seed_entry
            scored = True
            print(f"    elapsed={seed_entry['elapsed_minutes']:.1f}min")
        except Exception as exc:  # noqa: BLE001 -- one seed's failure must not lose the others
            errors[f"joint_seed{seed}"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"    WARNING: joint seed {seed} failed: {type(exc).__name__}: {exc}")

        write_results_and_cleanup(output_path, summary, errors, checkpoint_dir, scored)

    print("\n" + "=" * 60)
    print("DONE" if not errors else f"DONE with errors: {list(errors)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
