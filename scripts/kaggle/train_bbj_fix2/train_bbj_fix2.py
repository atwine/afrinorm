"""Retrain bbj once more -- this time with Unicode normalization included.

Background: scripts/kaggle/train_ibo_bbj_fix/ already retrained bbj with the
corrected no_repeat_ngram_size=0 default (DER 0.77 -> 0.391), but that run
predates afrinorm.data.afriadr.normalize_unicode being pushed to the code
dataset. Measured directly (not guessed): 89.5% of bbj's rows (4,294/4,795)
were stored in decomposed (NFD) Unicode form in the raw AfriADR data, all of
which load_split now normalizes to NFC. bbj has been the weakest-performing
language in every Phase 1 result so far, making this a real, plausible
contributor rather than routine cleanup.

No code change needed here beyond a fresh run: normalize_unicode is applied
automatically inside load_split (afrinorm.data.afriadr), so as long as the
code dataset this kernel installs includes that fix, this training run gets
it for free. Same config as the ibo/bbj fix run (max_length=512,
no_repeat_ngram_size=0 -- now the library default, passed explicitly anyway
for clarity) so the two runs isolate the normalization fix's effect alone.
"""

import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

LANG = "bbj"
NUM_EPOCHS = 5  # match every prior run for a fair comparison
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GENERATE_BATCH_SIZE = 8
MAX_LENGTH = 512

# From scripts/kaggle/train_ibo_bbj_fix/ (the C1 fix alone, no normalization) --
# printed alongside this run's results to isolate normalization's own effect.
PREVIOUS_RESULT_C1_FIX_ONLY = {
    "der": 0.390586675505469,
    "cer": 0.11699983763287838,
    "bleu": 32.696302669031326,
    "chrf": 70.60272499828483,
    "skeleton_violation_rate": 0.033566433566433566,
}
# From the very first training attempt (max_length=256, no_repeat_ngram_size=3) --
# the original, fully-suppressed baseline.
PREVIOUS_RESULT_ORIGINAL_RUN = {"der": 0.77, "cer": 0.44}


def main() -> None:
    print("=" * 60)
    print("AfriNorm: bbj retrain with Unicode normalization (fix 2 of 2)")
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

    from afrinorm.data import afriadr as afriadr_module
    from afrinorm.data.afriadr import load_split
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import TrainConfig, generate_predictions, train_byt5

    # Sanity check: confirm the installed package actually normalizes, so a
    # stale code-dataset push doesn't silently waste this entire run.
    if not hasattr(afriadr_module, "normalize_unicode"):
        print("FAIL: afrinorm.data.afriadr.normalize_unicode not found -- the "
              "installed package predates the normalization fix. Re-push the "
              "code dataset (scripts/kaggle/push_code_dataset.py) before "
              "re-running this kernel.")
        sys.exit(1)
    print(f"OK: normalize_unicode present ({inspect.getsourcefile(afriadr_module)}).")

    lang_start = time.time()
    working_dir = Path("/kaggle/working")

    train_examples = load_split(LANG, "train")
    val_examples = load_split(LANG, "validation")
    test_examples = load_split(LANG, "test")
    print(f"train={len(train_examples)} validation={len(val_examples)} test={len(test_examples)}")

    refs = [ex.target for ex in test_examples]
    texts = [ex.text for ex in test_examples]

    print("Scoring no-op baseline on the full (now-normalized) test set ...")
    before_scores = evaluate_all(refs, texts)
    for metric, value in before_scores.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nFine-tuning google/byt5-small: {NUM_EPOCHS} epochs, "
          f"batch size {TRAIN_BATCH_SIZE}, max_length={MAX_LENGTH} ...")
    config = TrainConfig(
        lang=LANG,
        output_dir=str(working_dir / "afrinorm_train_bbj_fix2"),
        max_length=MAX_LENGTH,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
    )
    model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
    print(f"Trained. Checkpoint at {checkpoint_dir} (stays on Kaggle).")

    lang_output_dir = checkpoint_dir.parent
    for sibling in lang_output_dir.glob("checkpoint-*"):
        if sibling.is_dir():
            shutil.rmtree(sibling)
            print(f"Removed intermediate checkpoint {sibling} (redundant with final/).")

    print(f"\nGenerating predictions on {len(test_examples)} test examples "
          f"(max_length={MAX_LENGTH}, no_repeat_ngram_size=0) ...")
    hyps = generate_predictions(
        model, tokenizer, texts,
        max_length=MAX_LENGTH, batch_size=GENERATE_BATCH_SIZE, no_repeat_ngram_size=0,
    )
    after_scores = evaluate_all(refs, hyps)
    for metric, value in after_scores.items():
        print(f"  {metric}: {value:.4f}")

    n_truncated = sum(1 for h, r in zip(hyps, refs) if len(h) < 0.6 * len(r))
    fraction_truncated = n_truncated / len(hyps)
    cer_improved = after_scores["cer"] < before_scores["cer"]
    elapsed_minutes = (time.time() - lang_start) / 60

    print("\n" + "=" * 60)
    print("THREE-WAY COMPARISON")
    print("=" * 60)
    print(f"  Original (max_length=256, ngram=3):        DER {PREVIOUS_RESULT_ORIGINAL_RUN['der']:.4f}  "
          f"CER {PREVIOUS_RESULT_ORIGINAL_RUN['cer']:.4f}")
    print(f"  C1 fix only (ngram=0, no normalization):    DER {PREVIOUS_RESULT_C1_FIX_ONLY['der']:.4f}  "
          f"CER {PREVIOUS_RESULT_C1_FIX_ONLY['cer']:.4f}")
    print(f"  C1 fix + Unicode normalization (this run):  DER {after_scores['der']:.4f}  "
          f"CER {after_scores['cer']:.4f}")
    print(f"  fraction_truncated_under_60pct={fraction_truncated:.4f} "
          f"cer_improved={cer_improved} elapsed={elapsed_minutes:.1f}min")

    n_samples = 5
    print(f"\nSample predictions (first {n_samples}):")
    for i in range(min(n_samples, len(test_examples))):
        print(f"  [{i}] input:      {texts[i]!r}")
        print(f"       reference:  {refs[i]!r}")
        print(f"       fine-tuned: {hyps[i]!r}")

    result = {
        "lang": LANG,
        "n_train": len(train_examples),
        "n_validation": len(val_examples),
        "n_test": len(test_examples),
        "epochs": NUM_EPOCHS,
        "max_length": MAX_LENGTH,
        "no_repeat_ngram_size": 0,
        "unicode_normalization": "NFC",
        "elapsed_minutes": elapsed_minutes,
        "before_noop": before_scores,
        "after_fix": after_scores,
        "previous_result_original_run": PREVIOUS_RESULT_ORIGINAL_RUN,
        "previous_result_c1_fix_only": PREVIOUS_RESULT_C1_FIX_ONLY,
        "fraction_truncated_under_60pct": fraction_truncated,
        "n_truncated_under_60pct": n_truncated,
        "cer_improved": cer_improved,
        "sample_predictions": [
            {"input": texts[i], "reference": refs[i], "fine_tuned": hyps[i]}
            for i in range(min(n_samples, len(test_examples)))
        ],
    }
    results_path = working_dir / "train_bbj_fix2_results.json"
    results_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
