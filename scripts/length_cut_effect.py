"""Bound how much the 511-byte length cut raises DER.

Test references longer than 511 UTF-8 bytes cannot be produced in full (see
scripts/afriadr_length_audit.py), and the marks beyond the cut count as errors. This script
rescores the saved predictions of seeds 45 and 46 with and without those sentences. Leaving them
out removes both the cut and any ordinary errors in them, so the difference is an upper bound on
the effect of the cut.

Usage: python scripts/length_cut_effect.py   (writes results/length_cut_effect.json)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from afrinorm.eval.metrics import compute_der

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "results" / "gpu" / "0004-seeds-45-46" / "predictions"
OUT = ROOT / "results" / "length_cut_effect.json"
LANGS = ("ibo", "wol", "yor", "fon", "bbj")
SEEDS = ("45", "46")
MAX_BYTES = 511


def rescore(lang: str, seed: str) -> dict:
    rows = [json.loads(line) for line in (PREDICTIONS / f"{lang}_seed{seed}.jsonl").open(encoding="utf-8")]
    refs = [r["reference"] for r in rows]
    hyps = [r["hypothesis"] for r in rows]
    keep = [i for i, ref in enumerate(refs) if len(ref.encode("utf-8")) <= MAX_BYTES]
    return {
        "n_test": len(rows),
        "n_over_limit": len(rows) - len(keep),
        "der_all": compute_der(refs, hyps),
        "der_without_over_limit": compute_der([refs[i] for i in keep], [hyps[i] for i in keep]),
    }


def main() -> None:
    summary = {}
    for lang in LANGS:
        per_seed = {seed: rescore(lang, seed) for seed in SEEDS}
        summary[lang] = {
            "per_seed": per_seed,
            "mean_der_all": statistics.mean(s["der_all"] for s in per_seed.values()),
            "mean_der_without_over_limit": statistics.mean(s["der_without_over_limit"] for s in per_seed.values()),
        }
    out = {
        "_meta": {
            "script": "scripts/length_cut_effect.py",
            "source": "results/gpu/0004-seeds-45-46/predictions (projected hypotheses)",
            "limit": f"references over {MAX_BYTES} UTF-8 bytes",
            "reading": "the difference is an upper bound on how much the length cut raises DER",
        },
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
