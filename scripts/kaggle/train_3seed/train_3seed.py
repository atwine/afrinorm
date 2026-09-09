"""Phase 1.5: re-run all 5 AfriADR languages with 3 seeds each, reporting
mean +/- std, and select each seed's best checkpoint by real CER (not
validation loss). See docs/design.html Phase 1.5 and
PHASE1_TRAINING_RESULTS.md's "what this means going forward":

    Re-run all 5 languages with 3 seeds instead of 1, reporting mean +/- std,
    and switch metric_for_best_model from validation loss to a real
    diacritic metric (DER or CER) -- the single-seed, loss-selected numbers
    from this round shouldn't be the ones that go in a paper.

Two independent things this closes:
  1. Every prior training run used exactly one seed per language, so it's
     unknown how much of the DER 0.06-0.39 spread across languages is
     genuine linguistic difficulty versus random-initialization noise.
  2. `load_best_model_at_end` previously picked the "best" checkpoint by
     validation loss, which doesn't necessarily pick the checkpoint that's
     actually best at restoring diacritics -- loss and DER/CER can diverge
     on an imbalanced byte-level vocabulary where most bytes (base letters)
     are always correct and only the diacritic marks are hard.

**Selection metric**: CER, via `TrainConfig(metric_for_best_model="cer")`
(see `afrinorm.models.byt5.build_compute_metrics`) -- the task brief's own
suggested default. CER is far cheaper per eval pass than DER's
`SequenceMatcher`-based alignment (real, since this eval loop runs every
epoch across 15 total runs), and is the standard proxy this project's own
cited literature already uses for this exact purpose. Not switched to DER
without a stronger reason to pay its cost 15x over.

**Seed choice**: 42, 43, 44 -- simple, unbiased consecutive integers (no
cherry-picking risk since they're just enumerated, not selected for good
performance after the fact). 42 specifically matches `TrainConfig.seed`'s
existing default, so that one seed's results stay directly comparable to
every prior single-seed run in this project as an extra sanity check.

**GPU-quota risk -- read before pushing.** `results/train_all_first_run_
partial.json`'s own `elapsed_minutes` field shows this project's 3 completed
single-seed runs took 46, 73, and 93 minutes each (~70 min average). 15 runs
(5 languages x 3 seeds) at that average is roughly 17-18 GPU-hours total --
plausibly within Kaggle's weekly free-tier quota in total, but almost
certainly beyond a single kernel session's own runtime limit. This script is
deliberately NOT hardcoded to "all 5 languages, all 3 seeds, one run": see
LANGUAGES_TO_TRAIN / SEEDS_TO_TRAIN below, which must be edited (or
overridden via env vars) to a language/seed subset before each
`kaggle kernels push`, splitting the full sweep across multiple pushes --
e.g. one push per language (5 pushes of ~3.5 GPU-hours each) is a reasonable
starting split, adjusted down further (e.g. one push per (language, seed)
pair, 15 pushes) if any single language's 3-seed run alone doesn't fit in
one session either.

Design decisions carried over unchanged from scripts/kaggle/train/train_all.py
(read that script first -- this one is a close variation on it):
  - Same 5 epochs / batch size 8 (already proven at this project's data
    scale) -- T9 is about seeds and selection metric, not about revisiting
    those hyperparameters.
  - Same incremental disk writes after every completed unit of work (here,
    every SEED, not just every language -- this run is the most
    timeout-prone this project has attempted).
  - Same reuse of `cleanup_intermediate_checkpoints` for Trainer's own
    intermediate checkpoint-N saves.
  - Try/except isolation extended to per-(language, seed) granularity: one
    seed failing must not lose the other two seeds' results for that
    language, or any other language's results.

**New disk-usage decision, not present in train_all.py (flagged explicitly,
not silently copied):** after scoring each seed, this script deletes that
seed's own "final" checkpoint too (not just Trainer's intermediate
checkpoint-N saves). T9's deliverable is the mean +/- std numbers, not a
reusable checkpoint per seed -- keeping all 15 full ~1.2 GB ByT5 checkpoints
around (as every prior training script does for its single checkpoint) risks
exactly the class of Kaggle disk-quota exhaustion this project has already
hit once (see `cleanup_intermediate_checkpoints`'s own docstring). If a
specific seed's checkpoint is wanted for later reuse, that's a deliberate
follow-up choice for whoever reviews these results, not something this
script should decide by default.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NUM_EPOCHS = 5
# Reduced from 8 -> 4: fon's 3-seed run hit CUDA OOM at batch 8 on all 3 seeds
# (same fix as T10's twi/bam OOM -- see PHASE1_TRAINING_RESULTS.md). bbj's
# already-committed batch-8 results are unaffected since T9 compares seeds
# within a language, not batch size across languages.
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
METRIC_FOR_BEST_MODEL = "cer"


def _resolve_subset(env_var: str, hardcoded_default: list) -> list:
    """Read a comma-separated override from `env_var` if set (e.g.
    `AFRINORM_T9_LANGUAGES=wol,yor`), otherwise fall back to
    `hardcoded_default`. Both mechanisms exist for the same reason: this
    script must be invoked for a language/seed SUBSET across multiple Kaggle
    pushes (see module docstring's GPU-quota estimate), and editing the
    hardcoded default before each push (matching train_all.py's own
    LANGUAGES_TO_TRAIN precedent) is the guaranteed-to-work mechanism -- the
    env var is an optional, zero-cost convenience on top of it, not a
    replacement for it.
    """
    raw = os.environ.get(env_var, "")
    values = [v.strip() for v in raw.split(",") if v.strip()]
    return values or hardcoded_default


def main() -> None:
    print("=" * 60)
    print("AfriNorm Phase 1.5: 3-seed reruns, CER-selected checkpoints")
    print("=" * 60)

    print("\nLocating and installing afrinorm from the attached dataset ...")
    input_root = Path("/kaggle/input")
    candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
    if not candidates:
        print("FAIL: afrinorm-code dataset not found under /kaggle/input.")
        sys.exit(1)
    dataset_dir = candidates[0].parent
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)], check=True)
    print("OK: package installed.")

    from afrinorm.data.afriadr import LANGUAGES, load_split
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import (
        TrainConfig,
        aggregate_seed_results,
        cleanup_intermediate_checkpoints,
        generate_predictions,
        train_byt5,
    )

    # EDIT THESE (or set the env vars below) before each `kaggle kernels
    # push` to select this run's language/seed subset -- see module
    # docstring's GPU-quota section. Left at "all 5 languages, all 3 seeds"
    # here only as the script's own documented full-scope default; a real
    # invocation should almost always narrow this.
    LANGUAGES_TO_TRAIN = _resolve_subset("AFRINORM_T9_LANGUAGES", list(LANGUAGES))
    SEEDS_TO_TRAIN = [int(s) for s in _resolve_subset("AFRINORM_T9_SEEDS", ["42", "43", "44"])]
    print(f"This run: languages={LANGUAGES_TO_TRAIN}  seeds={SEEDS_TO_TRAIN}")

    working_dir = Path("/kaggle/working")
    summary: dict[str, dict] = {}
    errors: dict[str, str] = {}

    for lang in LANGUAGES_TO_TRAIN:
        print("\n" + "=" * 60)
        print(f"Language: {lang}")
        print("=" * 60)
        try:
            train_examples = load_split(lang, "train")
            val_examples = load_split(lang, "validation")
            test_examples = load_split(lang, "test")
            print(f"  train={len(train_examples)} validation={len(val_examples)} "
                  f"test={len(test_examples)} (full splits, no caps)")
        except Exception as exc:  # noqa: BLE001 -- one language's data-loading
            # failure must not lose any other language's results.
            errors[lang] = f"data loading failed: {type(exc).__name__}: {exc}"
            print(f"  WARNING: {lang} data loading failed, skipping this "
                  f"language entirely: {errors[lang]}")
            continue

        refs = [ex.target for ex in test_examples]
        texts = [ex.text for ex in test_examples]
        per_seed_results: dict[str, dict] = {}
        per_seed_scores: list[dict[str, float]] = []

        for seed in SEEDS_TO_TRAIN:
            seed_start = time.time()
            error_key = f"{lang}_seed{seed}"
            print(f"\n  --- {lang}, seed={seed} ---")
            checkpoint_dir = None  # set inside try; deleted only after results are
            # safely written to disk below (code review finding: deleting it inside
            # the try block, before the write, left a window where a disk-full write
            # failure -- a real, documented risk on this project -- would lose a
            # seed's already-computed, already-scored results with no way to recover
            # them, since the checkpoint that could have been rescored was already gone).
            try:
                config = TrainConfig(
                    # A distinct "lang" per seed keeps each seed's checkpoint
                    # directory separate (train_byt5 writes to
                    # output_dir/config.lang/final) -- NOT a real AfriADR
                    # language code, just this run's own checkpoint namespace;
                    # the real language code is recorded separately below.
                    lang=f"{lang}_seed{seed}",
                    output_dir=str(working_dir / "afrinorm_train_3seed"),
                    num_train_epochs=NUM_EPOCHS,
                    per_device_train_batch_size=TRAIN_BATCH_SIZE,
                    per_device_eval_batch_size=EVAL_BATCH_SIZE,
                    seed=seed,
                    metric_for_best_model=METRIC_FOR_BEST_MODEL,
                )
                model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)

                for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                    print(f"    Removed intermediate checkpoint {removed} (redundant with final/).")

                print(f"    Generating predictions on {len(test_examples)} test examples ...")
                hyps = generate_predictions(model, tokenizer, texts)
                scores = evaluate_all(refs, hyps)
                elapsed_minutes = (time.time() - seed_start) / 60
                for metric, value in scores.items():
                    print(f"      {metric}: {value:.4f}")
                print(f"    elapsed={elapsed_minutes:.1f}min")

                per_seed_results[str(seed)] = {
                    "seed": seed,
                    "elapsed_minutes": elapsed_minutes,
                    "scores": scores,
                }
                per_seed_scores.append(scores)

            except Exception as exc:  # noqa: BLE001 -- one seed's failure must
                # not lose the other seeds for this language, or any other
                # language's results.
                errors[error_key] = f"{type(exc).__name__}: {exc}"
                print(f"    WARNING: {error_key} failed, continuing with "
                      f"remaining seeds/languages: {errors[error_key]}")

            # Write incrementally after EVERY seed, not just every language --
            # this run is the most timeout-prone this project has attempted.
            lang_summary = {
                "lang": lang,
                "n_train": len(train_examples),
                "n_validation": len(val_examples),
                "n_test": len(test_examples),
                "epochs": NUM_EPOCHS,
                "metric_for_best_model": METRIC_FOR_BEST_MODEL,
                "seeds_requested": SEEDS_TO_TRAIN,
                "seeds": per_seed_results,
            }
            if per_seed_scores:
                lang_summary["aggregated"] = aggregate_seed_results(per_seed_scores)
            summary[lang] = lang_summary

            results_path = working_dir / "train_3seed_results.json"
            results_path.write_text(
                json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"    Wrote (updated) {results_path}")

            # This seed's own "final" checkpoint is deleted here too, not just
            # Trainer's intermediate saves -- see module docstring's "new
            # disk-usage decision" section for why. Deliberately AFTER the results
            # write above (code review finding): deleting it before the write left
            # a window where a write failure (disk-full, a real documented risk on
            # this project) would lose a seed's already-scored results with no
            # checkpoint left to recover them from.
            if checkpoint_dir is not None:
                shutil.rmtree(checkpoint_dir)
                print(f"    Removed {checkpoint_dir} (scored and safely written; not needed after aggregation).")

    print("\n" + "=" * 60)
    print("ALL LANGUAGES/SEEDS PROCESSED (for this run's subset)")
    print("=" * 60)
    for lang, result in summary.items():
        if "aggregated" not in result:
            print(f"  {lang}: no successful seeds")
            continue
        der = result["aggregated"].get("der", {})
        cer = result["aggregated"].get("cer", {})
        n_ok = len(result["seeds"])
        print(f"  {lang}: {n_ok}/{len(result['seeds_requested'])} seeds succeeded -- "
              f"DER mean={der.get('mean', float('nan')):.4f} std={der.get('std', float('nan')):.4f}, "
              f"CER mean={cer.get('mean', float('nan')):.4f} std={cer.get('std', float('nan')):.4f}")
    if errors:
        print(f"  Failed (language or language_seed keys): {list(errors.keys())}")


if __name__ == "__main__":
    main()
