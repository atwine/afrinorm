"""Does NFC-vs-NFD character counting explain the Table 4 CER gap? (issue #17)

Section 5.3 found AfriNorm's CER for `Davlan/mT5_base_yoruba_adr` on the YAD test set (0.111)
about three times lower than Ayoola & Olukanmi's published 0.3485, and hypothesised that the
published CER counts characters in decomposed form (NFD), where each combining mark is its own
character. This rescoring takes the per-sentence predictions saved by
`scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py --work-dir ...` and computes CER and
WER on NFC and on NFD text. DER needs no rescoring: the harness decomposes text into letter units
internally, so it is the same under either form (recorded here as a cross-check).

Usage (from the repo root, project venv active):
    python scripts/rescore_yad_nfd.py \
        --predictions ../afrinorm_local_runs/yad/reproduce_ayoola_yad_checkpoint.jsonl \
        --output results/reproduce_ayoola_yad_nfd.json
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import jiwer

from afrinorm.eval.metrics import evaluate_all

PUBLISHED_CER = 0.3485  # Ayoola & Olukanmi (2026), Table 4, mT5_base_yoruba_adr row
PUBLISHED_WER = 0.1834
COMMITTED_RESULTS = Path(__file__).parent.parent / "results" / "reproduce_ayoola_yad.json"


def score_normalization_forms(refs: list[str], hyps: list[str]) -> dict[str, dict[str, float]]:
    """CER and WER on NFC and on NFD strings, plus DER from the harness on each form."""
    scores: dict[str, dict[str, float]] = {}
    for form in ("NFC", "NFD"):
        r = [unicodedata.normalize(form, text) for text in refs]
        h = [unicodedata.normalize(form, text) for text in hyps]
        scores[form] = {
            "cer": jiwer.cer(r, h),
            "wer": jiwer.wer(r, h),
            "der": evaluate_all(r, h)["der"],
        }
    return scores


def load_predictions(path: Path, n_expected: int) -> list[str]:
    """Hypotheses in test-set order from a checkpoint JSONL of {index, hypothesis} rows."""
    by_index: dict[int, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                by_index[row["index"]] = row["hypothesis"]
    missing = sorted(set(range(n_expected)) - set(by_index))
    if missing:
        raise ValueError(f"{len(missing)} test sentences have no prediction (first: {missing[:5]})")
    return [by_index[i] for i in range(n_expected)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, help="Checkpoint JSONL from the calibration run.")
    parser.add_argument("--output", required=True, help="Results JSON to write.")
    args = parser.parse_args()

    from afrinorm.data.yad import load_split

    test_examples = load_split("test", diacritic_condition="no_diac")
    refs = [example.target for example in test_examples]
    hyps = load_predictions(Path(args.predictions), len(refs))

    forms = score_normalization_forms(refs, hyps)
    harness = evaluate_all(refs, hyps)
    committed = json.loads(COMMITTED_RESULTS.read_text(encoding="utf-8"))["afrinorm_scores"]
    reproduced = {metric: harness[metric] - committed[metric] for metric in committed}

    result = {
        "_meta": {
            "script": "scripts/rescore_yad_nfd.py",
            "question": "Does counting characters in NFD instead of NFC explain the Table 4 CER gap?",
            "predictions": "Rerun of the calibration (Davlan/mT5_base_yoruba_adr, YAD test, no_diac).",
            "n_test": len(refs),
        },
        "published": {"cer": PUBLISHED_CER, "wer": PUBLISHED_WER},
        "by_normalization_form": forms,
        "relative_diff_to_published_cer": {
            form: (scores["cer"] - PUBLISHED_CER) / PUBLISHED_CER for form, scores in forms.items()
        },
        "rerun_minus_committed_scores": reproduced,
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for form, scores in forms.items():
        print(f"{form}: CER {scores['cer']:.4f}  WER {scores['wer']:.4f}  DER {scores['der']:.4f}")
    print(f"Published CER {PUBLISHED_CER}. Largest rerun-vs-committed difference: "
          f"{max(abs(v) for v in reproduced.values()):.2e}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
