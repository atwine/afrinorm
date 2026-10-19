"""Count AfriADR sentences longer than the model's 512-token limit.

ByT5 reads one token per UTF-8 byte and appends one end-of-sequence token, so a sentence fits
only if it has at most 511 bytes. Longer inputs and targets are cut at that point in training
and in decoding (afrinorm.models.byt5, max_length=512). This script counts, per language and
split, the inputs and targets that do not fit, and the inputs that the joint model's language
tag ("<lang> ", 6 bytes) pushes over the limit. It also records the skeleton violation rate of
the input against the reference: the share of test sentences whose letters already differ
before any model runs, which is the floor that skeleton projection cannot go below.

Usage: python scripts/afriadr_length_audit.py   (writes results/afriadr_length_audit.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from afrinorm.data.afriadr import load_split
from afrinorm.eval.metrics import compute_skeleton_violation_rate

OUT = ROOT / "results" / "afriadr_length_audit.json"
LANGS = ("ibo", "yor", "wol", "fon", "bbj")
SPLITS = ("train", "validation", "test")
MAX_TOKENS = 512
MAX_BYTES = MAX_TOKENS - 1  # one token is the end-of-sequence marker


def too_long(text: str) -> bool:
    return len(text.encode("utf-8")) > MAX_BYTES


def audit() -> dict:
    summary = {}
    for lang in LANGS:
        per_split = {}
        for split in SPLITS:
            examples = load_split(lang, split)
            inputs_over = sum(too_long(e.text) for e in examples)
            tagged_over = sum(too_long(f"<{lang}> {e.text}") for e in examples)
            per_split[split] = {
                "n_sentences": len(examples),
                "n_inputs_over_limit": inputs_over,
                "n_targets_over_limit": sum(too_long(e.target) for e in examples),
                "n_inputs_pushed_over_by_tag": tagged_over - inputs_over,
            }
        test = load_split(lang, "test")
        per_split["test"]["input_vs_reference_skeleton_violation_rate"] = compute_skeleton_violation_rate(
            [e.target for e in test], [e.text for e in test]
        )
        summary[lang] = per_split
    return {
        "_meta": {
            "script": "scripts/afriadr_length_audit.py",
            "limit": f"{MAX_TOKENS} tokens = {MAX_BYTES} UTF-8 bytes plus the end-of-sequence token",
            "tag": "'<lang> ' prepended by the joint model, 6 bytes",
            "data": "AfriADR as loaded by afrinorm.data.afriadr.load_split (NFC)",
        },
        "summary": summary,
    }


def main() -> None:
    OUT.write_text(json.dumps(audit(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
