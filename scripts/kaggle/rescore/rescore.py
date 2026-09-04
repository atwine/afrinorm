"""Rescoring-only follow-up to scripts/kaggle/train/train_all.py.

Question this answers: the completed wol/yor training run showed a very high
`skeleton_violation_rate` (90-97%), and a small-sample diagnostic (10 real test
predictions, see handoff log) suggested most of that is caused by genuine model
mistakes (typos, truncation), not the recurring capitalization artifact -- the
opposite of what was first assumed. This kernel reruns that same classification
across the FULL test sets (1500 wol, 1558 yor) instead of 10 sentences, to get a
real percentage rather than a sample-based estimate.

No training happens here. It reloads the two checkpoints already fine-tuned and
saved by atwine/afrinorm-train (attached via kernel_sources) and only runs
inference + scoring -- cheap compared to the original training run.
"""

import json
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

import torch


def main() -> None:
    print("=" * 60)
    print("AfriNorm: full-test-set case-artifact rescoring (wol, yor)")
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
    from afrinorm.eval.metrics import (
        _to_letter_units,
        compute_der,
        compute_truncation_rate,
        evaluate_all,
    )
    from afrinorm.models.byt5 import generate_predictions, load_model_and_tokenizer

    def casefold_der(refs: list[str], hyps: list[str]) -> float:
        return compute_der([r.casefold() for r in refs], [h.casefold() for h in hyps])

    def classify_spans(ref: str, hyp: str) -> tuple[int, int]:
        """Return (case_only_diacritic_positions, real_diacritic_positions) for
        one pair -- same alignment metrics.py's compute_der uses, but classifying
        each non-equal opcode span as a pure case difference (ref == hyp once
        casefolded) vs. a genuine divergence (typo, substitution, truncation).
        """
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

    working_dir = Path("/kaggle/working")
    results: dict[str, dict] = {}

    for lang in ("wol", "yor"):
        print("\n" + "=" * 60)
        print(f"Language: {lang}")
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
        print(f"  Generating predictions on {len(test_examples)} test examples ...")
        hyps = generate_predictions(model, tokenizer, texts)

        scores = evaluate_all(refs, hyps)
        ci_der = casefold_der(refs, hyps)
        relative_drop = (1 - ci_der / scores["der"]) if scores["der"] else 0.0

        fraction_truncated_60 = compute_truncation_rate(refs, hyps)
        n_truncated = round(fraction_truncated_60 * len(hyps))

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
            "n_test": len(test_examples),
            "der": scores["der"],
            "der_case_insensitive": ci_der,
            "relative_der_drop_from_case_insensitivity": relative_drop,
            "diacritic_error_positions_total": total,
            "diacritic_error_positions_case_only": total_case_only,
            "diacritic_error_positions_real_divergence": total_real,
            "case_only_fraction_of_error_positions": case_only_fraction,
            "n_hypotheses_under_60pct_of_reference_length": n_truncated,
            "fraction_hypotheses_under_60pct_of_reference_length": fraction_truncated_60,
            "full_scores": scores,
        }
        results[lang] = result

        print(f"  DER as scored today:                    {scores['der']:.4f}")
        print(f"  DER if case-folded before scoring:      {ci_der:.4f}")
        print(f"  Relative drop from case-insensitivity:  {100 * relative_drop:.1f}%")
        print(f"  Diacritic error positions: {total} total -- "
              f"{total_case_only} case-only ({100 * case_only_fraction:.1f}%), "
              f"{total_real} real divergence")
        print(f"  Hypotheses under 60% of reference length (likely truncated): "
              f"{n_truncated}/{len(hyps)} ({100 * fraction_truncated_60:.1f}%)")

        out_path = working_dir / "rescore_results.json"
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Wrote (updated) {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
