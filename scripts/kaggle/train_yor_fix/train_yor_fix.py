"""Fix and verify: retrain yor with the DEFAULT_MAX_LENGTH bump (256 -> 512, see
src/afrinorm/models/byt5.py) that scripts/kaggle/rescore/ confirmed was needed.

Background: the original full run (scripts/kaggle/train/) reported yor DER 1.00 -> 0.68,
worse than its training-data size suggested it should be. scripts/kaggle/rescore/ found why:
52.4% of yor's test predictions (816/1,558) were truncated to under 60% of the reference
length -- max_length=256 was cutting sentences off mid-generation. Measuring the real
tokenized length of every yor target sentence confirmed 24.2% exceed 256 tokens (p95=393,
p99=533). This script retrains ONLY yor (not all 5 languages -- the other 4 don't need it,
or need it much less) with the new max_length=512, and reports before/after including the
same truncation-rate check, so the fix is verified, not assumed.

Batch size is reduced from the original run's 8 to 4: doubling max_length roughly doubles
activation memory and more than doubles attention compute, and this project already hit a
real CUDA OOM once from underestimating a similar tradeoff (batch 8 -> 16 at max_length=256,
see CHANGELOG.md). Being conservative here costs a bit of speed, not correctness.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

NUM_EPOCHS = 5  # match the original run for a fair before/after comparison
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GENERATE_BATCH_SIZE = 8
MAX_LENGTH = 512
N_SAMPLE_PREDICTIONS = 5

# From the original full run (scripts/kaggle/train/) and the rescore confirmation
# (scripts/kaggle/rescore/) -- printed alongside the new results for direct comparison.
# Caveat (code review finding, staging..development): this baseline predates
# afrinorm.data.afriadr.normalize_unicode, which load_split now applies
# unconditionally -- so the DER/CER delta below isn't purely a max_length effect,
# it's also confounded by NFC normalization. Measured directly elsewhere (bbj,
# the language most affected by NFD rows: 89.5% of rows) the normalization effect
# alone is small (DER moved only 0.391 -> 0.386), so this is unlikely to change
# the conclusion here, but it's an undisclosed second variable worth naming.
PREVIOUS_RESULT = {
    "der": 0.6842604249234547,
    "cer": 0.5919615833969624,
    "fraction_truncated_under_60pct": 0.5237483953786907,
}


def main() -> None:
    print("=" * 60)
    print("AfriNorm: yor retrain with max_length=512 (fix + verify)")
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

    lang = "yor"
    working_dir = Path("/kaggle/working")
    lang_start = time.time()

    train_examples = load_split(lang, "train")
    val_examples = load_split(lang, "validation")
    test_examples = load_split(lang, "test")
    print(f"train={len(train_examples)} validation={len(val_examples)} test={len(test_examples)}")

    refs = [ex.target for ex in test_examples]
    texts = [ex.text for ex in test_examples]

    print("Scoring no-op baseline on the full test set ...")
    before_scores = evaluate_all(refs, texts)
    for metric, value in before_scores.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nFine-tuning google/byt5-small: {NUM_EPOCHS} epochs, "
          f"batch size {TRAIN_BATCH_SIZE}, max_length={MAX_LENGTH} ...")
    config = TrainConfig(
        lang=lang,
        output_dir=str(working_dir / "afrinorm_train_yor_fix"),
        max_length=MAX_LENGTH,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
    )
    model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
    print(f"Trained. Checkpoint at {checkpoint_dir} (stays on Kaggle).")

    for removed in cleanup_intermediate_checkpoints(checkpoint_dir):
        print(f"Removed intermediate checkpoint {removed} (redundant with final/).")

    print(f"\nGenerating predictions on {len(test_examples)} test examples "
          f"(max_length={MAX_LENGTH}) ...")
    hyps = generate_predictions(
        model, tokenizer, texts,
        max_length=MAX_LENGTH, batch_size=GENERATE_BATCH_SIZE,
        # Pinned explicitly, not relying on the library default: this script
        # ran when the default was still 3, and its PREVIOUS_RESULT baseline
        # above was measured under that value. Pinning it means this script
        # stays correct (keeps isolating only max_length) even after the
        # library default changes -- the exact fragility a code review found
        # here (development..feature/phase1-full-training): a future default
        # change would otherwise silently confound this before/after comparison.
        no_repeat_ngram_size=3,
    )
    after_scores = evaluate_all(refs, hyps)
    for metric, value in after_scores.items():
        print(f"  {metric}: {value:.4f}")

    fraction_truncated = compute_truncation_rate(refs, hyps)
    n_truncated = round(fraction_truncated * len(hyps))

    elapsed_minutes = (time.time() - lang_start) / 60
    cer_improved = after_scores["cer"] < before_scores["cer"]

    print("\n" + "=" * 60)
    print("BEFORE vs AFTER (max_length 256 -> 512)")
    print("=" * 60)
    print(f"  DER:                {PREVIOUS_RESULT['der']:.4f}  ->  {after_scores['der']:.4f}")
    print(f"  CER:                {PREVIOUS_RESULT['cer']:.4f}  ->  {after_scores['cer']:.4f}")
    print(f"  Truncated fraction: {PREVIOUS_RESULT['fraction_truncated_under_60pct']:.4f}  ->  "
          f"{fraction_truncated:.4f}")
    print(f"  elapsed={elapsed_minutes:.1f}min cer_improved={cer_improved}")

    n_samples = min(N_SAMPLE_PREDICTIONS, len(test_examples))
    print(f"\nSample predictions (first {n_samples}):")
    for i in range(n_samples):
        print(f"  [{i}] input:      {texts[i]!r}")
        print(f"       reference:  {refs[i]!r}")
        print(f"       fine-tuned: {hyps[i]!r}")

    result = {
        "lang": lang,
        "n_train": len(train_examples),
        "n_validation": len(val_examples),
        "n_test": len(test_examples),
        "epochs": NUM_EPOCHS,
        "max_length": MAX_LENGTH,
        "elapsed_minutes": elapsed_minutes,
        "before_noop": before_scores,
        "after_fix": after_scores,
        "previous_result_max_length_256": PREVIOUS_RESULT,
        "fraction_truncated_under_60pct": fraction_truncated,
        "n_truncated_under_60pct": n_truncated,
        "cer_improved": cer_improved,
        "sample_predictions": [
            {"input": texts[i], "reference": refs[i], "fine_tuned": hyps[i]}
            for i in range(n_samples)
        ],
    }
    results_path = working_dir / "train_yor_fix_results.json"
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
