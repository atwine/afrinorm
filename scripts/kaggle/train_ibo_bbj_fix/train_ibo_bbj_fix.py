"""Retrain ibo and bbj from scratch with the corrected defaults confirmed by
scripts/kaggle/rescore_no_ngram/: max_length=512 (up from the original 256) and,
critically, no_repeat_ngram_size=0 (disabled -- was 3, applied at the byte level,
and confirmed to be suppressing every Phase 1 result across wol/yor/fon).

Unlike those three languages, ibo and bbj cannot simply be rescored: their
original checkpoints from the first training attempt no longer exist (the
wol/yor recovery run overwrote the shared atwine/afrinorm-train kernel's output
before either could be rescored). This is a real training run, not inference.

Batch size is 4, not the original run's 8, for the same reason as the yor/fon
fixes: max_length=512 roughly doubles activation memory and more than doubles
attention compute relative to the original max_length=256 runs, and this project
already hit a real CUDA OOM once from underestimating that tradeoff.

Both language defaults (max_length, no_repeat_ngram_size) now match
src/afrinorm/models/byt5.py's own corrected defaults -- passed explicitly below
anyway, so this script stays correct even if those defaults change later.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

LANGUAGES_TO_TRAIN = ["ibo", "bbj"]
NUM_EPOCHS = 5  # match every prior run for a fair comparison
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GENERATE_BATCH_SIZE = 8
MAX_LENGTH = 512
N_SAMPLE_PREDICTIONS = 5

# From PHASE1_TRAINING_RESULTS.md (the original max_length=256, no_repeat_ngram_size=3 run).
# Printed alongside the new results for a direct before/after comparison.
# Caveat (code review finding, staging..development): this baseline predates
# afrinorm.data.afriadr.normalize_unicode, which load_split now applies
# unconditionally -- so on top of the max_length/no_repeat_ngram_size changes this
# script already isolates, the delta below is also confounded by NFC normalization.
# Measured directly elsewhere (bbj, the language most affected by NFD rows: 89.5%
# of rows) the normalization effect alone is small (DER moved only 0.391 -> 0.386),
# so this is unlikely to change the conclusion here, but it's an undisclosed
# second variable worth naming.
PREVIOUS_RESULTS = {
    "ibo": {"der": 0.74, "cer": 0.439},
    "bbj": {"der": 0.77, "cer": 0.440},
}


def main() -> None:
    print("=" * 60)
    print("AfriNorm: ibo/bbj retrain with corrected defaults (max_length=512, "
          "no_repeat_ngram_size=0)")
    print("=" * 60)

    print("\nLocating and installing afrinorm from the attached code dataset ...")
    input_root = Path("/kaggle/input")
    candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
    if not candidates:
        print("FAIL: afrinorm-code dataset not found under /kaggle/input.")
        sys.exit(1)
    dataset_dir = candidates[0].parent
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)], check=True)
    print("OK: package installed.")

    from afrinorm.data.afriadr import load_split
    from afrinorm.eval.metrics import compute_truncation_rate, evaluate_all
    from afrinorm.models.byt5 import (
        TrainConfig,
        cleanup_intermediate_checkpoints,
        generate_predictions,
        train_byt5,
    )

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
                  f"batch size {TRAIN_BATCH_SIZE}, max_length={MAX_LENGTH} ...")
            config = TrainConfig(
                lang=lang,
                output_dir=str(working_dir / "afrinorm_train_ibo_bbj_fix"),
                max_length=MAX_LENGTH,
                num_train_epochs=NUM_EPOCHS,
                per_device_train_batch_size=TRAIN_BATCH_SIZE,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
            )
            model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
            print(f"  Trained. Checkpoint at {checkpoint_dir} (stays on Kaggle).")

            for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
                print(f"  Removed intermediate checkpoint {removed} (redundant with final/).")

            print(f"  Generating predictions on {len(test_examples)} test examples "
                  f"(max_length={MAX_LENGTH}, no_repeat_ngram_size=0) ...")
            hyps = generate_predictions(
                model, tokenizer, texts,
                max_length=MAX_LENGTH, batch_size=GENERATE_BATCH_SIZE, no_repeat_ngram_size=0,
            )
            after_scores = evaluate_all(refs, hyps)
            for metric, value in after_scores.items():
                print(f"    {metric}: {value:.4f}")

            fraction_truncated = compute_truncation_rate(refs, hyps)
            n_truncated = round(fraction_truncated * len(hyps))
            cer_improved = after_scores["cer"] < before_scores["cer"]

            elapsed_minutes = (time.time() - lang_start) / 60
            prev = PREVIOUS_RESULTS[lang]
            print("\n  BEFORE (original max_length=256, ngram=3) vs AFTER (corrected):")
            print(f"    DER: {prev['der']:.4f} -> {after_scores['der']:.4f}")
            print(f"    CER: {prev['cer']:.4f} -> {after_scores['cer']:.4f}")
            print(f"  fraction_truncated_under_60pct={fraction_truncated:.4f} "
                  f"cer_improved={cer_improved} elapsed={elapsed_minutes:.1f}min")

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
                "max_length": MAX_LENGTH,
                "no_repeat_ngram_size": 0,
                "elapsed_minutes": elapsed_minutes,
                "before_noop": before_scores,
                "after_fix": after_scores,
                "previous_result_original_run": prev,
                "fraction_truncated_under_60pct": fraction_truncated,
                "n_truncated_under_60pct": n_truncated,
                "cer_improved": cer_improved,
                "sample_predictions": [
                    {"input": texts[i], "reference": refs[i], "fine_tuned": hyps[i]}
                    for i in range(n_samples)
                ],
            }
            summary[lang] = lang_result

        except Exception as exc:  # noqa: BLE001 -- one language's failure must not
            # lose the other, same pattern as scripts/kaggle/train/train_all.py.
            errors[lang] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING: {lang} failed, continuing with remaining languages: "
                  f"{errors[lang]}")

        results_path = working_dir / "train_ibo_bbj_fix_results.json"
        results_path.write_text(
            json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  Wrote (updated) {results_path}")

    print("\n" + "=" * 60)
    print("ALL LANGUAGES PROCESSED")
    print("=" * 60)
    for lang, result in summary.items():
        b, a = result["before_noop"]["der"], result["after_fix"]["der"]
        print(f"  {lang}: DER {b:.4f} -> {a:.4f}")
    if errors:
        print(f"  Failed languages: {list(errors.keys())}")


if __name__ == "__main__":
    main()
