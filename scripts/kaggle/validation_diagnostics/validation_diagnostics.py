"""Redo the max_length/truncation/case-artifact diagnostics on the VALIDATION
split, not test.

Every diagnostic this project has run so far (scripts/kaggle/rescore/,
scripts/kaggle/rescore_no_ngram/) scored against each language's TEST split.
That's a methodology problem: decisions like "raise max_length" or "the case
artifact is a minor factor" were made by looking at test-set results, which
risks tuning conclusions to the exact data being used to report final numbers
(design.html Section 9 / Phase 1.5 audit finding). This kernel re-runs the
same diagnostics against VALIDATION instead, so we can see whether the same
conclusions hold on data that didn't inform those decisions.

This is close to a generalization of scripts/kaggle/rescore_no_ngram/
(inference only, no retraining, reload each language's current best checkpoint)
plus scripts/kaggle/rescore/'s case-artifact classification, with two
differences:
  - all 5 languages, not the 3 that had surviving checkpoints when
    rescore_no_ngram ran (ibo/bbj have since been retrained and their new
    checkpoints exist);
  - the VALIDATION split, not test.

Decoding settings are NOT overridden: generate_predictions uses its own current
defaults (no_repeat_ngram_size=0, enforce_skeleton=True), since this is
measuring *current* behavior, not reproducing a historical number. See
TIER3_PROTOCOL.md for why pinning these deliberately matters.

No training happens here. It reloads the 5 checkpoints already fine-tuned and
saved by the training kernels (attached via kernel_sources) and only runs
inference + scoring -- cheap compared to any training run.
"""

import json
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

import torch

# Each language's current best checkpoint lives in a different Kaggle kernel's
# output. "source_kernel_slug" names which of this kernel's 5 attached
# kernel_sources should provide the checkpoint -- see select_checkpoint()
# below: with 5 sources attached and the original atwine/afrinorm-train able to
# mount a same-named `<lang>/final` directory alongside a language-specific
# "-fix" source, picking "whichever rglob finds first" is not safe (code review
# finding, development..feature/phase1-full-training). "max_length" is the
# value each language's checkpoint was trained with and must be passed back to
# generate_predictions so inference sees the same length bound the model was
# trained under -- NOT a knob being tuned here.
LANGUAGE_CONFIG = {
    "wol": {
        "max_length": 256,
        "source_kernel_slug": "afrinorm-train",
    },
    "yor": {
        "max_length": 512,
        "source_kernel_slug": "afrinorm-train-yor-fix",
    },
    "fon": {
        "max_length": 512,
        "source_kernel_slug": "afrinorm-train-fon-fix",
    },
    "ibo": {
        "max_length": 512,
        "source_kernel_slug": "afrinorm-train-ibo-bbj-fix",
    },
    "bbj": {
        "max_length": 512,
        "source_kernel_slug": "afrinorm-train-bbj-fix2",
    },
}


def select_checkpoint(input_root: Path, lang: str, expected_source_slug: str) -> Path | None:
    """Pick the `<lang>/final` checkpoint mounted from the kernel source we
    actually expect for this language, not just whichever `rglob` enumerates
    first. `Path.rglob` gives no ordering guarantee, and with 5 kernel_sources
    attached (the original training run plus 4 language-specific "-fix" reruns),
    more than one of them can mount a same-named `<lang>/final` directory --
    `[0]` on the unordered result could silently pick the stale checkpoint
    while still generating with the *new* max_length, a checkpoint/config
    mismatch that would go completely unnoticed (code review finding,
    development..feature/phase1-full-training). Sorted for determinism; prefers
    a path containing the expected source's kernel slug, and falls back to the
    first sorted candidate with a loud warning rather than guessing silently.

    Copied verbatim from scripts/kaggle/rescore_no_ngram/rescore_no_ngram.py --
    same logic this project already standardized on, not a reimplemention.
    """
    all_candidates = sorted(
        (p for p in input_root.rglob(f"{lang}/final") if p.is_dir()), key=str
    )
    if not all_candidates:
        return None
    matching_expected = [p for p in all_candidates if expected_source_slug in p.parts]
    if matching_expected:
        return matching_expected[0]
    print(f"  WARNING: no checkpoint for {lang} matched the expected source "
          f"'{expected_source_slug}'; found {len(all_candidates)} candidate(s) "
          f"from other source(s) instead: {all_candidates}. Using the first "
          f"(sorted deterministically) -- verify this is the intended checkpoint.")
    return all_candidates[0]


def casefold_der(refs: list[str], hyps: list[str]) -> float:
    """DER after case-folding both sides -- measures how much of the raw DER
    is attributable to case differences alone vs. genuine diacritic divergence.

    Copied verbatim from scripts/kaggle/rescore/rescore.py (where it's defined
    inline as a closure over compute_der). Kept as a module-level function here
    so it's testable without a Kaggle run.
    """
    from afrinorm.eval.metrics import compute_der

    return compute_der([r.casefold() for r in refs], [h.casefold() for h in hyps])


def classify_spans(ref: str, hyp: str) -> tuple[int, int]:
    """Return (case_only_diacritic_positions, real_diacritic_positions) for
    one pair -- same alignment metrics.py's compute_der uses, but classifying
    each non-equal opcode span as a pure case difference (ref == hyp once
    casefolded) vs. a genuine divergence (typo, substitution, truncation).

    Copied verbatim from scripts/kaggle/rescore/rescore.py (where it's defined
    inline). Kept as a module-level function here so it's testable without a
    Kaggle run. The import of _to_letter_units is deferred to call time for the
    same reason rescore.py defers it: the afrinorm package isn't installed until
    the kernel bootstrap runs, so a top-level import would fail at collection
    time under plain pytest on a machine without the package.
    """
    from afrinorm.eval.metrics import _to_letter_units

    ref_units = _to_letter_units(ref)
    hyp_units = _to_letter_units(hyp)
    ref_bases = [u.base for u in ref_units]
    hyp_bases = [u.base for u in hyp_units]
    matcher = SequenceMatcher(a=ref_bases, b=hyp_bases, autojunk=False)
    case_only = 0
    real = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        ref_span = "".join(ref_bases[i1:i2])
        hyp_span = "".join(hyp_bases[j1:j2])
        bearing = sum(1 for u in ref_units[i1:i2] if u.has_diacritic)
        if ref_span != "" and ref_span.casefold() == hyp_span.casefold():
            case_only += bearing
        else:
            real += bearing
    return case_only, real


def main() -> None:
    print("=" * 60)
    print("AfriNorm: validation-split diagnostics (truncation + case artifact)")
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
    from afrinorm.models.byt5 import generate_predictions, load_model_and_tokenizer

    working_dir = Path("/kaggle/working")
    results: dict[str, dict] = {}

    for lang, cfg in LANGUAGE_CONFIG.items():
        print("\n" + "=" * 60)
        print(f"Language: {lang}  (max_length={cfg['max_length']}, split=validation)")
        print("=" * 60)

        try:
            checkpoint_dir = select_checkpoint(input_root, lang, cfg["source_kernel_slug"])
            if checkpoint_dir is None:
                print(f"  SKIP: no saved checkpoint found for {lang} under /kaggle/input")
                results[lang] = {"error": "no checkpoint found"}
                continue
            print(f"  Loading checkpoint from {checkpoint_dir}")
            model, tokenizer = load_model_and_tokenizer(str(checkpoint_dir))
            if torch.cuda.is_available():
                model = model.to("cuda")

            # VALIDATION split, not test -- the whole point of this kernel.
            val_examples = load_split(lang, "validation")
            refs = [ex.target for ex in val_examples]
            texts = [ex.text for ex in val_examples]
            print(f"  Generating predictions on {len(val_examples)} validation examples "
                  f"(current library defaults: no_repeat_ngram_size=0, enforce_skeleton=True) ...")
            # No no_repeat_ngram_size / enforce_skeleton override: measure current
            # behavior, not a historical number. max_length is the only override,
            # and only because each checkpoint was trained under a different bound.
            hyps = generate_predictions(model, tokenizer, texts, max_length=cfg["max_length"])

            scores = evaluate_all(refs, hyps)
            fraction_truncated = compute_truncation_rate(refs, hyps)
            n_truncated = round(fraction_truncated * len(hyps))

            # Case-artifact classification (same logic as scripts/kaggle/rescore/).
            ci_der = casefold_der(refs, hyps)
            relative_drop = (1 - ci_der / scores["der"]) if scores["der"] else 0.0

            total_case_only = 0
            total_real = 0
            for ref, hyp in zip(refs, hyps):
                c, r = classify_spans(ref, hyp)
                total_case_only += c
                total_real += r
            total = total_case_only + total_real
            case_only_fraction = (total_case_only / total) if total else 0.0

            result = {
                "lang": lang,
                "split": "validation",
                "max_length": cfg["max_length"],
                "n_validation": len(val_examples),
                # Full metric suite -- directly comparable to the test-split numbers
                # in results/rescore_no_ngram.json and PHASE1_TRAINING_RESULTS.md.
                "scores": scores,
                # Truncation diagnostic (same field names as rescore_no_ngram.json).
                "fraction_truncated_under_60pct": fraction_truncated,
                "n_truncated_under_60pct": n_truncated,
                # Case-artifact diagnostic (same field names as
                # results/rescore_case_artifact.json).
                "der": scores["der"],
                "der_case_insensitive": ci_der,
                "relative_der_drop_from_case_insensitivity": relative_drop,
                "diacritic_error_positions_total": total,
                "diacritic_error_positions_case_only": total_case_only,
                "diacritic_error_positions_real_divergence": total_real,
                "case_only_fraction_of_error_positions": case_only_fraction,
            }
            results[lang] = result

            print(f"  DER (validation):                        {scores['der']:.4f}")
            print(f"  DER if case-folded before scoring:       {ci_der:.4f}")
            print(f"  Relative drop from case-insensitivity:   {100 * relative_drop:.1f}%")
            print(f"  Diacritic error positions: {total} total -- "
                  f"{total_case_only} case-only ({100 * case_only_fraction:.1f}%), "
                  f"{total_real} real divergence")
            print(f"  Truncated (<60% ref length): "
                  f"{n_truncated}/{len(hyps)} ({100 * fraction_truncated:.1f}%)")
        except Exception as exc:  # noqa: BLE001 -- one language's failure must not
            # lose the others, same pattern as scripts/kaggle/train/train_all.py.
            # Added during Claude's Tier 3 review (code review finding): the
            # original version had no per-language isolation, so a crash on
            # language 3 of 5 would take down the whole kernel run instead of
            # preserving 1-2's already-computed results and trying 4-5 anyway.
            results[lang] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  WARNING: {lang} failed, continuing with remaining languages: "
                  f"{results[lang]['error']}")

        out_path = working_dir / "validation_diagnostics_results.json"
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Wrote (updated) {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
