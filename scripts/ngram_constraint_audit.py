"""How often a byte-level `no_repeat_ngram_size=3` forbids the correct output (Section 4.2).

ByT5 decodes one UTF-8 byte per step, so `no_repeat_ngram_size=3` bans any 3-byte
sequence from appearing twice in an output. A reference whose bytes repeat any
3-byte window (overlapping windows included, as in Hugging Face's implementation)
therefore cannot be generated exactly under that setting. This counts such
references in each AfriADR test split, as the pipeline loads them (NFC).

First measured for the project audit (`docs/PROPOSED_UPDATES.md`, finding C1);
this script recomputes it so the paper's figure comes from a committed result.

Run from the repo root with the project venv active:
    python scripts/ngram_constraint_audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from afrinorm.data.afriadr import LANGUAGES, load_split

NGRAM_SIZE = 3
OUTPUT_PATH = Path(__file__).parent.parent / "results" / "ngram_constraint_audit.json"


def has_repeated_byte_ngram(text: str, n: int = NGRAM_SIZE) -> bool:
    """True if any n-byte window of the UTF-8 encoding occurs more than once."""
    data = text.encode("utf-8")
    seen: set[bytes] = set()
    for i in range(len(data) - n + 1):
        window = data[i : i + n]
        if window in seen:
            return True
        seen.add(window)
    return False


def main() -> None:
    summary: dict[str, dict] = {}
    for lang in LANGUAGES:
        refs = [ex.target for ex in load_split(lang, "test")]
        n_blocked = sum(has_repeated_byte_ngram(r) for r in refs)
        summary[lang] = {
            "n_test": len(refs),
            "n_with_repeated_byte_trigram": n_blocked,
            "fraction_with_repeated_byte_trigram": n_blocked / len(refs),
        }
        print(f"{lang}: {n_blocked}/{len(refs)} = {n_blocked / len(refs):.3f}")

    result = {
        "_meta": {
            "script": "scripts/ngram_constraint_audit.py",
            "definition": (
                "Fraction of AfriADR test references (NFC, as loaded by "
                "afrinorm.data.afriadr.load_split) whose UTF-8 bytes repeat at least one "
                f"{NGRAM_SIZE}-byte window, so a byte-level no_repeat_ngram_size={NGRAM_SIZE} "
                "decoder cannot produce them exactly."
            ),
        },
        "summary": summary,
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
