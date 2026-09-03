"""Test the project audit's C1 finding directly: does removing the byte-level
no_repeat_ngram_size=3 constraint fix truncation where max_length alone couldn't?

Background: generate_predictions() forbids the decoder from ever repeating the same
3-byte sequence within a sentence -- added during the Phase 1 smoke test to stop an
undertrained model from looping. Measured for the audit: 89-98% of real test
references contain a repeated byte trigram, so for almost every sentence the decoder
is forbidden from producing the correct output and must do something else instead.
The yor max_length fix (256 -> 512) mostly resolved truncation (52.4% -> 3.3%), but
the identical fix barely moved fon (still 50.1% truncated) -- evidence pointing away
from length as fon's bottleneck and toward this constraint as the shared root cause.

This kernel reloads the CURRENT best checkpoint for each language that still exists
(wol from the original run at max_length=256; yor and fon from their max_length=512
fix runs) and regenerates with no_repeat_ngram_size=0 (disabled), keeping each
language's own max_length as the only length bound -- no retraining, inference only.

ibo and bbj are not included: their original checkpoints no longer exist (the wol/yor
recovery run overwrote the shared training kernel's output before either could be
rescored), so there is nothing to reload for them in this pass.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

# Already-documented numbers for each language's current best checkpoint, for a
# direct before/after comparison in this kernel's own output (no need to cross-
# reference multiple files afterward).
LANGUAGE_CONFIG = {
    "wol": {
        "max_length": 256,
        "previous": {"der": 0.3359223300970874, "cer": 0.18488138764138182,
                     "fraction_truncated_under_60pct": 0.046},
    },
    "yor": {
        "max_length": 512,
        "previous": {"der": 0.5264761194261823, "cer": 0.3312006108387073,
                     "fraction_truncated_under_60pct": 0.03273427471116817},
    },
    "fon": {
        "max_length": 512,
        "previous": {"der": 0.7435215239716916, "cer": 0.5640027720536603,
                     "fraction_truncated_under_60pct": 0.5009499683343889},
    },
}


def main() -> None:
    print("=" * 60)
    print("AfriNorm: rescoring with no_repeat_ngram_size disabled (C1 test)")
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
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import generate_predictions, load_model_and_tokenizer

    working_dir = Path("/kaggle/working")
    results: dict[str, dict] = {}

    for lang, cfg in LANGUAGE_CONFIG.items():
        print("\n" + "=" * 60)
        print(f"Language: {lang}  (max_length={cfg['max_length']})")
        print("=" * 60)

        checkpoint_candidates = [p for p in input_root.rglob(f"{lang}/final") if p.is_dir()]
        if not checkpoint_candidates:
            print(f"  SKIP: no saved checkpoint found for {lang} under /kaggle/input")
            continue
        checkpoint_dir = checkpoint_candidates[0]
        print(f"  Loading checkpoint from {checkpoint_dir}")
        model, tokenizer = load_model_and_tokenizer(str(checkpoint_dir))
        if torch.cuda.is_available():
            model = model.to("cuda")

        test_examples = load_split(lang, "test")
        refs = [ex.target for ex in test_examples]
        texts = [ex.text for ex in test_examples]
        print(f"  Generating predictions on {len(test_examples)} test examples "
              f"with no_repeat_ngram_size=0 ...")
        hyps = generate_predictions(
            model, tokenizer, texts,
            max_length=cfg["max_length"], no_repeat_ngram_size=0,
        )

        scores = evaluate_all(refs, hyps)
        n_truncated = sum(1 for h, r in zip(hyps, refs) if len(h) < 0.6 * len(r))
        fraction_truncated = n_truncated / len(hyps)

        prev = cfg["previous"]
        result = {
            "lang": lang,
            "max_length": cfg["max_length"],
            "n_test": len(test_examples),
            "previous_with_ngram_constraint": prev,
            "new_without_ngram_constraint": scores,
            "fraction_truncated_under_60pct": fraction_truncated,
            "n_truncated_under_60pct": n_truncated,
            "der_delta": scores["der"] - prev["der"],
            "cer_delta": scores["cer"] - prev["cer"],
            "truncation_delta": fraction_truncated - prev["fraction_truncated_under_60pct"],
        }
        results[lang] = result

        print(f"  DER:  {prev['der']:.4f}  ->  {scores['der']:.4f}  "
              f"({result['der_delta']:+.4f})")
        print(f"  CER:  {prev['cer']:.4f}  ->  {scores['cer']:.4f}  "
              f"({result['cer_delta']:+.4f})")
        print(f"  Truncated: {prev['fraction_truncated_under_60pct']:.4f}  ->  "
              f"{fraction_truncated:.4f}  ({result['truncation_delta']:+.4f})")

        out_path = working_dir / "rescore_no_ngram_results.json"
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Wrote (updated) {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
