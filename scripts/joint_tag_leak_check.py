"""Count how often the joint model copied its language tag into its output.

The joint model reads inputs that start with a tag such as "<yor> " and should never write that
tag back. This script scans the saved test predictions of the three joint runs (seeds 42 to 44),
in both the raw and the projected output, for any of the five tags.

Usage: python scripts/joint_tag_leak_check.py   (writes results/joint_tag_leak.json)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("0010-joint-seed42", "0011-joint-seed43", "0012-joint-seed44")
OUT = ROOT / "results" / "joint_tag_leak.json"
TAG = re.compile(r"<(ibo|yor|wol|fon|bbj)>")
OUTPUT_FIELDS = ("hypothesis", "hypothesis_unprojected")


def main() -> None:
    per_run = {}
    for run in RUNS:
        counts = {"n_outputs": 0, "n_with_tag": 0}
        for path in sorted((ROOT / "results" / "gpu" / run / "predictions").glob("*.jsonl")):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    counts["n_outputs"] += 1
                    counts["n_with_tag"] += any(TAG.search(row.get(k, "")) for k in OUTPUT_FIELDS)
        per_run[run] = counts
    out = {
        "_meta": {
            "script": "scripts/joint_tag_leak_check.py",
            "source": "results/gpu/001[0-2]-joint-seed4*/predictions",
            "checked_fields": list(OUTPUT_FIELDS),
        },
        "per_run": per_run,
        "n_outputs": sum(c["n_outputs"] for c in per_run.values()),
        "n_with_tag": sum(c["n_with_tag"] for c in per_run.values()),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}: {out['n_with_tag']} of {out['n_outputs']} outputs contain a tag")


if __name__ == "__main__":
    main()
