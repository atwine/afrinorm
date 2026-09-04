"""Fix and verify: retrain fon with the DEFAULT_MAX_LENGTH bump (256 -> 512, see
src/afrinorm/models/byt5.py) already applied for yor (scripts/kaggle/train_yor_fix/).

Background: fon's original result (scripts/kaggle/train/, first attempt: DER 1.00 -> 0.77,
CER 0.173 -> 0.606) was never rescored for truncation the way wol/yor were -- fon's checkpoint
from that run no longer exists (the recovery run's kernel push only retrained wol/yor,
overwriting the shared atwine/afrinorm-train kernel's output; confirmed by attempting to pull
fon's checkpoint before writing this script -- it's gone). So there is no direct "before"
truncation percentage for fon the way yor had 52.4%.

What IS confirmed, independently, before touching any code: re-tokenizing fon's real target
sentences with the actual ByT5 tokenizer shows 18.1% exceed the old 256-token cap (p99=557) --
close to yor's 24.2% (p99=533) and the same failure mode. Raising max_length to 512 covers
99% of fon's targets (only 1.4% still exceed it), same margin as it gave yor.

This script retrains fon from scratch with max_length=512 (batch size reduced 8 -> 4 for the
same memory-headroom reason as the yor fix) and reports the new truncation rate directly,
comparing DER/CER against the already-documented original numbers.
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

# From PHASE1_TRAINING_RESULTS.md (the original max_length=256 run). No truncation
# percentage is available for fon specifically -- see module docstring for why.
# Caveat (code review finding, staging..development): this baseline predates
# afrinorm.data.afriadr.normalize_unicode, which load_split now applies
# unconditionally -- so the DER/CER delta below isn't purely a max_length effect,
# it's also confounded by NFC normalization. Measured directly elsewhere (bbj,
# the language most affected by NFD rows: 89.5% of rows) the normalization effect
# alone is small (DER moved only 0.391 -> 0.386), so this is unlikely to change
# the conclusion here, but it's an undisclosed second variable worth naming.
PREVIOUS_RESULT = {
    "der": 0.77,
    "cer": 0.606,
    "fraction_truncated_under_60pct": None,
}


def main() -> None:
    print("=" * 60)
    print("AfriNorm: fon retrain with max_length=512 (fix + verify)")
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

    lang = "fon"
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
        output_dir=str(working_dir / "afrinorm_train_fon_fix"),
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
    print(f"  Truncated fraction: unknown (fon's original checkpoint was overwritten before "
          f"it could be measured)  ->  {fraction_truncated:.4f}")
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
    results_path = working_dir / "train_fon_fix_results.json"
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
