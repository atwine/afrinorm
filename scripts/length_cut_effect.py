"""Measure how much the 511-byte length cut raises DER.

ByT5 reads and writes at most 511 bytes of text per sentence, so in a test reference longer
than that, every marked letter beyond the cut stays unmarked and counts as an error (see
scripts/afriadr_length_audit.py). This script reports two numbers per language:

- ``share_of_marks_beyond_cut``: marked letters beyond the cut, as a share of all marked letters
  in the test set. The cut cannot raise DER by more than this, whatever the model does.
- ``der_before_cut``: DER of the saved predictions of seeds 45 and 46 scored only on the part of
  each sentence before the cut. It estimates DER without the cut, assuming the model would
  restore the marks beyond it as well as the rest.

Usage: python scripts/length_cut_effect.py   (writes results/length_cut_effect.json)
"""

from __future__ import annotations

import json
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from afrinorm.eval.metrics import _to_letter_units, compute_der
from afrinorm.models.byt5 import DEFAULT_MAX_LENGTH

PREDICTIONS = ROOT / "results" / "gpu" / "0004-seeds-45-46" / "predictions"
OUT = ROOT / "results" / "length_cut_effect.json"
LANGS = ("ibo", "wol", "yor", "fon", "bbj")
SEEDS = ("45", "46")
MAX_BYTES = DEFAULT_MAX_LENGTH - 1  # one token is the end-of-sequence marker


def unit_text(unit) -> str:
    return unicodedata.normalize("NFC", unit.base + "".join(unit.diacritics))


def units_before_cut(text: str) -> int:
    """Number of letter units that end within the first MAX_BYTES bytes of the NFC text."""
    offset = 0
    for count, unit in enumerate(_to_letter_units(text)):
        offset += len(unit_text(unit).encode("utf-8"))
        if offset > MAX_BYTES:
            return count
    return len(_to_letter_units(text))


def head(text: str, n_units: int) -> str:
    return unicodedata.normalize("NFC", "".join(unit_text(u) for u in _to_letter_units(text)[:n_units]))


def load(lang: str, seed: str) -> list[dict]:
    with (PREDICTIONS / f"{lang}_seed{seed}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def marks_beyond_cut(references: list[str]) -> tuple[int, int]:
    total = beyond = 0
    for ref in references:
        cut = units_before_cut(ref)
        for index, unit in enumerate(_to_letter_units(ref)):
            if unit.has_diacritic:
                total += 1
                beyond += index >= cut
    return beyond, total


def rescore(rows: list[dict]) -> dict:
    refs = [r["reference"] for r in rows]
    hyps = [r["hypothesis"] for r in rows]
    cuts = [units_before_cut(ref) for ref in refs]
    return {
        "der_all": compute_der(refs, hyps),
        "der_before_cut": compute_der([head(r, c) for r, c in zip(refs, cuts, strict=True)],
                                      [head(h, c) for h, c in zip(hyps, cuts, strict=True)]),
    }


def main() -> None:
    summary = {}
    for lang in LANGS:
        rows = {seed: load(lang, seed) for seed in SEEDS}
        refs = [r["reference"] for r in rows[SEEDS[0]]]
        beyond, total = marks_beyond_cut(refs)
        per_seed = {seed: rescore(seed_rows) for seed, seed_rows in rows.items()}
        summary[lang] = {
            "n_test": len(refs),
            "n_references_over_limit": sum(len(r.encode("utf-8")) > MAX_BYTES for r in refs),
            "n_marked_letters": total,
            "n_marked_letters_beyond_cut": beyond,
            "share_of_marks_beyond_cut": beyond / total if total else 0.0,
            "per_seed": per_seed,
            "mean_der_all": statistics.mean(s["der_all"] for s in per_seed.values()),
            "mean_der_before_cut": statistics.mean(s["der_before_cut"] for s in per_seed.values()),
        }
    out = {
        "_meta": {
            "script": "scripts/length_cut_effect.py",
            "source": "results/gpu/0004-seeds-45-46/predictions (projected hypotheses)",
            "limit": f"{MAX_BYTES} UTF-8 bytes of NFC text plus the end-of-sequence token",
            "reading": "share_of_marks_beyond_cut bounds how much the cut can raise DER; "
                       "der_before_cut estimates DER without the cut",
        },
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
