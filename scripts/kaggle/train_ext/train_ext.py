"""Phase 2: first real training run on the 3 language-extension languages
(Ewe, Bambara, Twi) added in T10 -- full MAFAND-MT train/val/test splits,
fine-tuning google/byt5-small, same pipeline and hyperparameters as Phase 1's
scripts/kaggle/train/train_all.py.

This is the actual test of the "language-agnostic" claim (docs/design.html
Section 4.2): the config-driven pipeline should train on these 3 languages
with zero code changes beyond the data loader swap below -- a config plus an
aligned corpus, nothing else. If something breaks here, that's exactly the
hidden AfriADR-specific assumption Phase 2 exists to surface.

Design decisions carried over unchanged from train_all.py (read that script
first -- this one is a close variation, not a new design):
- 5 epochs / batch size 8 -- proven at Phase 1's data scale (2k-7k examples
  per language); these 3 languages' real train sizes (twi 3,337 / bam 3,013 /
  ewe 2,026, confirmed via GitHub's Contents API before committing to these
  languages, see handoff/tasks/t10-language-extension-data-pipeline.md) sit
  in the same range, so no reason to retune yet.
- Checkpoints stay on Kaggle (not auto-pulled locally) -- pull with
  run_kernel.py's --output-file-pattern for logs/json only.
- Per-language incremental disk writes, same reasoning as train_all.py: one
  language's failure or a timeout partway through must not lose the others.
- Per-language try/except isolation, reusing cleanup_intermediate_checkpoints.

New relative to train_all.py:
- Data comes from afrinorm.data.mafand_mt (MAFAND-MT translation corpus,
  diacritics stripped by this project's own strip_diacritics -- the first
  time this pipeline trains on self-synthesized rather than Masakhane-
  pre-synthesized pairs) instead of afrinorm.data.afriadr. No AfriADR-style
  validation split exists for these languages -- MAFAND-MT only publishes
  train/dev/test, so "dev" is used wherever train_all.py used "validation".
- MAFAND-MT downloads directly from GitHub raw content at runtime (no
  attached Kaggle dataset needed for the data itself, unlike AfriADR's
  HuggingFace Hub download) -- enable_internet: true in kernel-metadata.json
  already covers this, same as T8c's YAD download.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

NUM_EPOCHS = 5
# Reduced from 8 (train_all.py's proven value) to 4 after the first real run of
# this script hit CUDA OOM training twi and bam (ewe, run in the same session,
# trained fine at batch 8). No single clean root cause was confirmed -- twi/bam
# do have a small tail of longer sentences than ewe, but yor (Phase 1) trained
# fine at batch 8 with an even longer max-length outlier, so this reads as
# genuine GPU memory variance under real load rather than one deterministic
# bug. Batch size 4 is the standard, well-understood lever for this exact
# error regardless of the precise cause.
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
N_SAMPLE_PREDICTIONS = 5

# EDIT THIS (or set AFRINORM_TRAIN_EXT_LANGUAGES) to select a language subset
# for a retry push, matching scripts/kaggle/train_3seed/train_3seed.py's
# pattern -- e.g. if only one language needs retraining, there's no need to
# re-run the others. Left at all 3 here as the script's own documented
# full-scope default (real results for all three already exist in
# results/train_ext.json from the runs that produced this script's current
# form -- see PHASE1_TRAINING_RESULTS.md's "Phase 2" section).
_raw_subset = os.environ.get("AFRINORM_TRAIN_EXT_LANGUAGES", "")
LANGUAGES_TO_TRAIN = tuple(v.strip() for v in _raw_subset.split(",") if v.strip()) or (
    "twi", "bam", "ewe",
)


def main() -> None:
    print("=" * 60)
    print("AfriNorm Phase 2: first training run, Ewe/Bambara/Twi (T10)")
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

    from afrinorm.data.mafand_mt import load_split
    from afrinorm.eval.metrics import evaluate_all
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
            val_examples = load_split(lang, "dev")
            test_examples = load_split(lang, "test")
            print(f"  train={len(train_examples)} dev={len(val_examples)} "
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
                output_dir=str(working_dir / "afrinorm_train_ext"),
                num_train_epochs=NUM_EPOCHS,
                per_device_train_batch_size=TRAIN_BATCH_SIZE,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
            )
            model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
            print(f"  Trained. Checkpoint at {checkpoint_dir} (stays on Kaggle).")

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
                "n_dev": len(val_examples),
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
            # lose the others; see scripts/kaggle/train/train_all.py for the same pattern.
            errors[lang] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING: {lang} failed, continuing with remaining languages: "
                  f"{errors[lang]}")

        # Write incrementally after every language -- not buffered to the end --
        # so a later timeout/error doesn't lose already-completed results.
        results_path = working_dir / "train_ext_results.json"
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
