"""Phase 1: the REAL training run -- full AfriADR train/val/test splits, all
5 languages, fine-tuning google/byt5-small on real GPU hardware.

Not a smoke test (see scripts/kaggle/train_smoke/ for that). This is the
actual Phase 1 deliverable: a results table per language, scored with the
same eval harness Phase 0 validated.

Design decisions, and why:
- 5 epochs per language: a conservative middle ground for full-dataset
  fine-tuning at this scale (2k-7k examples/language) -- enough to move well
  past the smoke test's undertrained 8-epochs-on-200-examples result, without
  committing the whole weekly GPU quota to a single run. Under-trained
  languages can be re-run with more epochs once these results are in.
- Checkpoints saved under /kaggle/working (Kaggle retains and exposes them on
  the kernel's own page) but NOT auto-pulled locally -- run this via
  run_kernel.py with --output-file-pattern '\\.(log|json|txt)$' (see that
  script's docstring; pulling a full checkpoint broke mid-download once).
- Per-language results are written to disk immediately after each language
  finishes, not buffered until the whole run completes -- if the kernel times
  out or errors partway through (a real risk: 5 languages x full data x 5
  epochs is several hours), whatever languages did finish are still safely
  on disk when Kaggle commits the run's output.
- Each language is wrapped in its own try/except, same reasoning as
  scripts/inspect_afriadr.py's Phase 0 fix: one language failing must not
  lose the others.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

NUM_EPOCHS = 5
# Reverted from 16: doubling batch size on the assumption fp16 would cover it caused an
# immediate CUDA OOM on both wol and yor ("Tried to allocate 56.00 MiB... 14.53 GiB
# already in use" -- fp16's savings weren't enough headroom for byte-level sequences up
# to 256 long). 8 is the value proven across every successful run so far (smoke tests,
# bbj/fon/ibo). fp16 itself (see TrainConfig.use_fp16) stays on as a real, independent
# speed lever -- the batch-size increase was the part that was too aggressive, not fp16.
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
N_SAMPLE_PREDICTIONS = 5


def main() -> None:
    print("=" * 60)
    print("AfriNorm Phase 1: full-dataset training, all 5 AfriADR languages")
    print("=" * 60)

    print("\nLocating and installing afrinorm from the attached dataset ...")
    input_root = Path("/kaggle/input")
    candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
    if not candidates:
        print("FAIL: afrinorm-code dataset not found under /kaggle/input.")
        sys.exit(1)
    dataset_dir = candidates[0].parent
    print(f"Found afrinorm code at: {dataset_dir}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)], check=True)
    print("OK: package installed.")

    from afrinorm.data.afriadr import LANGUAGES, load_split
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import (
        TrainConfig,
        cleanup_intermediate_checkpoints,
        generate_predictions,
        train_byt5,
    )

    # Defaults to all 5 languages, matching this script's own banner/docstring.
    # Historical note: the run that actually produced this project's original
    # wol/yor results was a one-off recovery after a disk-space bug (bbj/fon/ibo
    # had already completed and were left out to avoid re-spending GPU quota) --
    # that was a temporary hardcoded override of this line, not the default
    # behavior. Restored to LANGUAGES here so a future rerun of this script does
    # what it says it does instead of silently training a 2-language subset
    # while printing "all 5 AfriADR languages" (code review finding,
    # staging..development).
    LANGUAGES_TO_TRAIN = LANGUAGES

    working_dir = Path("/kaggle/working")
    summary: dict[str, dict] = {}
    errors: dict[str, str] = {}

    for lang in LANGUAGES_TO_TRAIN:
        lang_start = time.time()
        print("\n" + "=" * 60)
        print(f"Language: {lang}")
        print("=" * 60)
        try:
            train_examples = load_split(lang, "train")
            val_examples = load_split(lang, "validation")
            test_examples = load_split(lang, "test")
            print(f"  train={len(train_examples)} validation={len(val_examples)} "
                  f"test={len(test_examples)} (full splits, no caps)")

            refs = [ex.target for ex in test_examples]
            texts = [ex.text for ex in test_examples]

            print("  Scoring no-op baseline on the full test set ...")
            before_scores = evaluate_all(refs, texts)
            for metric, value in before_scores.items():
                print(f"    {metric}: {value:.4f}")

            print(f"  Fine-tuning google/byt5-small: {NUM_EPOCHS} epochs, "
                  f"batch size {TRAIN_BATCH_SIZE} ...")
            config = TrainConfig(
                lang=lang,
                output_dir=str(working_dir / "afrinorm_train"),
                num_train_epochs=NUM_EPOCHS,
                per_device_train_batch_size=TRAIN_BATCH_SIZE,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
            )
            model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
            print(f"  Trained. Checkpoint at {checkpoint_dir} (stays on Kaggle).")

            # Trainer's own intermediate "checkpoint-N" saves (needed during training for
            # load_best_model_at_end) are redundant with checkpoint_dir ("final") once
            # training is done, and roughly double the on-disk footprint per language.
            # Confirmed the hard way: without this cleanup, 5 languages' worth of
            # checkpoints exhausted /kaggle/working's disk quota partway through language 4
            # (wol errored with a corrupted checkpoint write, yor failed outright with
            # "No space left on device"). Removing them keeps only the one checkpoint per
            # language worth keeping, without abandoning "checkpoints stay on Kaggle for
            # later retrieval" -- that still applies to each language's final/ directory.
            for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                print(f"  Removed intermediate checkpoint {removed} (redundant with final/).")

            print(f"  Generating predictions on {len(test_examples)} test examples ...")
            hyps = generate_predictions(model, tokenizer, texts)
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

            lang_result = {
                "lang": lang,
                "n_train": len(train_examples),
                "n_validation": len(val_examples),
                "n_test": len(test_examples),
                "epochs": NUM_EPOCHS,
                "elapsed_minutes": elapsed_minutes,
                "before": before_scores,
                "after": after_scores,
                "cer_improved": cer_improved,
                "skeleton_stayed_sane": skeleton_stayed_sane,
                "sample_predictions": [
                    {"input": texts[i], "reference": refs[i], "fine_tuned": hyps[i]}
                    for i in range(n_samples)
                ],
            }
            summary[lang] = lang_result

        except Exception as exc:  # noqa: BLE001 -- one language's failure must not
            # lose the others; see scripts/inspect_afriadr.py for the same pattern.
            errors[lang] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING: {lang} failed, continuing with remaining languages: "
                  f"{errors[lang]}")

        # Write incrementally after every language -- not buffered to the end --
        # so a later timeout/error doesn't lose already-completed results.
        results_path = working_dir / "train_all_results.json"
        results_path.write_text(
            json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  Wrote (updated) {results_path}")

    print("\n" + "=" * 60)
    print("ALL LANGUAGES PROCESSED")
    print("=" * 60)
    for lang, result in summary.items():
        b, a = result["before"]["cer"], result["after"]["cer"]
        print(f"  {lang}: CER {b:.4f} -> {a:.4f}  "
              f"({'improved' if result['cer_improved'] else 'not improved'})")
    if errors:
        print(f"  Failed languages: {list(errors.keys())}")


if __name__ == "__main__":
    main()
