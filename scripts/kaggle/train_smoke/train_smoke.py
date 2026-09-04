"""Phase 1 training smoke test: a small but REAL fine-tuning run, proving the
training pipeline actually works with real pretrained weights and a real
GPU, not just that the code imports cleanly.

Trains ByT5-small on a slice of Yorùbá (chosen because Phase 0's
VALIDATION.md showed it has the highest no-op CER of the 5 AfriADR
languages -- the most room to show a real, measurable improvement) and
reports before/after scores against the SAME eval harness Phase 0 validated.

This is deliberately small (200 train examples, a handful of epochs) -- a
smoke test, not the real Phase 1 result. The real run uses the full training
set and runs longer; this just proves the pipeline is sound, and gives an
early read on whether the approach is learning at all, before spending the
full GPU budget on a longer run.

The checkpoint is saved under /kaggle/working so Kaggle retains it (browsable
and downloadable from the kernel's own page whenever actually needed) -- but
run_kernel.py should be invoked with --output-file-pattern so the ~1.2GB
checkpoint is never auto-pulled to whatever machine ran this (see that
script's docstring for why: it happened once, broke mid-download, wasted
real time).
"""

import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    print("=" * 60)
    print("AfriNorm Phase 1 training smoke test")
    print("=" * 60)

    print("\n[1/5] Locating and installing afrinorm from the attached dataset ...")
    input_root = Path("/kaggle/input")
    candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
    if not candidates:
        print("FAIL: afrinorm-code dataset not found under /kaggle/input.")
        sys.exit(1)
    dataset_dir = candidates[0].parent
    print(f"Found afrinorm code at: {dataset_dir}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)], check=True)
    print("OK: package installed.")

    from afrinorm.data.afriadr import load_split
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import TrainConfig, generate_predictions, train_byt5

    LANG = "yor"
    N_TRAIN = 200
    N_VAL = 50
    N_TEST = 30
    EPOCHS = 8

    print(f"\n[2/5] Loading AfriADR '{LANG}' splits (capped for a smoke run: "
          f"{N_TRAIN} train / {N_VAL} val / {N_TEST} test) ...")
    train_examples = load_split(LANG, "train")[:N_TRAIN]
    val_examples = load_split(LANG, "validation")[:N_VAL]
    test_examples = load_split(LANG, "test")[:N_TEST]

    print("\n[3/5] Scoring the no-op baseline on this exact test subset (before training) ...")
    refs = [ex.target for ex in test_examples]
    texts = [ex.text for ex in test_examples]
    noop_hyps = texts
    before_scores = evaluate_all(refs, noop_hyps)
    for metric, value in before_scores.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\n[4/5] Fine-tuning google/byt5-small on {N_TRAIN} examples, {EPOCHS} epochs ...")
    config = TrainConfig(
        lang=LANG,
        output_dir="/kaggle/working/afrinorm_smoke_checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
    )
    model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
    print(f"OK: trained. Checkpoint at {checkpoint_dir} (stays on Kaggle -- see this "
          "script's docstring on why it isn't auto-pulled locally).")

    print(f"\n[5/5] Generating predictions on the {N_TEST}-example test subset and re-scoring ...")
    # Relies on generate_predictions' default (no_repeat_ngram_size=0, disabled).
    # An earlier version of this script pinned =3 to guard against an undertrained
    # model degenerating into repetition -- but that constraint was later found
    # (see byt5.py's own generate_predictions docstring) to suppress CORRECT output
    # on real checkpoints by forbidding legitimate repeated byte sequences, which
    # would give this smoke test false "not yet a clean improvement" failures for
    # the wrong reason. Per that docstring's own guidance: if a future undertrained
    # checkpoint reproduces real repetition, fix the training run, don't re-enable
    # this here (code review finding, staging..development).
    trained_hyps = generate_predictions(model, tokenizer, texts)
    after_scores = evaluate_all(refs, trained_hyps)
    for metric, value in after_scores.items():
        print(f"  {metric}: {value:.4f}")

    print("\nSample predictions (first 5 test examples) -- read these, not just the")
    print("numbers, to sanity-check what the model is actually doing:")
    for i in range(min(5, len(test_examples))):
        print(f"  [{i}] input:      {texts[i]!r}")
        print(f"       reference:  {refs[i]!r}")
        print(f"       no-op:      {noop_hyps[i]!r}")
        print(f"       fine-tuned: {trained_hyps[i]!r}")

    print("\n" + "=" * 60)
    print("BEFORE (no-op) vs AFTER (fine-tuned) on the same test subset:")
    for metric in before_scores:
        b, a = before_scores[metric], after_scores[metric]
        direction = "better" if _is_improvement(metric, b, a) else "WORSE or unchanged"
        print(f"  {metric:22s} {b:.4f} -> {a:.4f}  ({direction})")
    print("=" * 60)

    # Deliberately NOT just "did DER go down" -- that alone is misleading (confirmed
    # the hard way: DER can tick down by a rounding amount while CER/BLEU/skeleton
    # violations get catastrophically worse from degenerate generation). Require CER
    # to genuinely improve AND skeleton violations to not spike as the real signal.
    cer_improved = after_scores["cer"] < before_scores["cer"]
    skeleton_stayed_sane = after_scores["skeleton_violation_rate"] <= before_scores[
        "skeleton_violation_rate"
    ] + 0.1
    pipeline_healthy = cer_improved and skeleton_stayed_sane

    if pipeline_healthy:
        print("\nRESULT: CER improved and skeleton violations stayed low -- real learning "
              "signal, not just a favorable DER rounding. Pipeline validated end-to-end.")
    else:
        print("\nRESULT: Not yet a clean improvement (check cer_improved="
              f"{cer_improved}, skeleton_stayed_sane={skeleton_stayed_sane} above). "
              "Read the sample predictions above before assuming this is just "
              "'needs more training' -- confirm the model is producing plausible-length, "
              "plausible-script output and not degenerate repetition.")

    results_path = Path("/kaggle/working/smoke_train_results.json")
    results_path.write_text(
        json.dumps(
            {
                "lang": LANG,
                "n_train": N_TRAIN,
                "n_test": N_TEST,
                "epochs": EPOCHS,
                "before": before_scores,
                "after": after_scores,
                "cer_improved": cer_improved,
                "skeleton_stayed_sane": skeleton_stayed_sane,
                "pipeline_healthy": pipeline_healthy,
                "sample_predictions": [
                    {
                        "input": texts[i],
                        "reference": refs[i],
                        "no_op": noop_hyps[i],
                        "fine_tuned": trained_hyps[i],
                    }
                    for i in range(min(5, len(test_examples)))
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {results_path}")


def _is_improvement(metric: str, before: float, after: float) -> bool:
    lower_is_better = {"cer", "wer", "der", "wder"}
    if metric in lower_is_better:
        return after < before
    # diacritic_recall is defined as exactly 1 - der (see metrics.py), so it must
    # agree with der's verdict above, not fall through to the unconditional True
    # below -- without this, the same false-negative count could print "WORSE or
    # unchanged" on der's row and "better" on diacritic_recall's row in the same
    # table (code review finding, staging..development). precision/f1 don't have
    # der's exact mirror relationship but share the same higher-is-better polarity.
    if metric in {"bleu", "chrf", "diacritic_precision", "diacritic_recall", "diacritic_f1"}:
        return after > before
    return True  # skeleton_violation_rate: no strong prior, don't flag either way


if __name__ == "__main__":
    main()
