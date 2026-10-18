"""Run plan #21: score ByT5 test predictions with and without skeleton
projection, from the per-sentence predictions saved by the seeds 45-46 GPU run
(results/gpu/0004-seeds-45-46/predictions/<lang>_seed<seed>.jsonl).

Two things are measured, because the raw CER comparison turned out to mix in a
data artifact:

* CER/WER as reported in the paper, and the same after collapsing every run of
  whitespace to one plain space. AfriADR's references for `bbj` (and a few `wol`
  and `fon` rows) use U+00A0 no-break spaces where the undiacritized input has
  plain spaces. The model learns to emit U+00A0; projection rebuilds the output
  from the input, whose spaces are plain, so raw CER charges projection for
  every no-break space. DER, WDER and diacritic F1 skip whitespace and are not
  affected.
* Per sentence, among the sentences projection changes: whether the projected
  output is closer to the reference than the raw output (character edit
  distance), on the whitespace-collapsed text.

Writes results/projection_on_off.json. Run from the repo root:
    python scripts/projection_on_off.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PREDICTIONS = ROOT / "results" / "gpu" / "0004-seeds-45-46" / "predictions"
OUTPUT = ROOT / "results" / "projection_on_off.json"
LANGS = ("bbj", "fon", "ibo", "wol", "yor")
SEEDS = (45, 46)
WHITESPACE = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def edit_distance(a: str, b: str) -> int:
    """Character Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def whitespace_inventory(texts: list[str]) -> dict[str, int]:
    counts = collections.Counter(char for text in texts for char in text if char.isspace())
    return {f"U+{ord(char):04X}": n for char, n in sorted(counts.items())}


def sentence_effects(rows: list[dict]) -> dict:
    """Among sentences that projection changes, how often it moves the output closer
    to (helped) or further from (hurt) the reference, on whitespace-collapsed text."""
    out = {"changed": 0, "changed_after_collapsing_whitespace": 0, "helped": 0, "hurt": 0,
           "tied": 0, "edits_projected": 0, "edits_unprojected": 0}
    for row in rows:
        if row["hypothesis"] == row["hypothesis_unprojected"]:
            continue
        out["changed"] += 1
        ref, proj, raw = (collapse_whitespace(row[k]) for k in
                          ("reference", "hypothesis", "hypothesis_unprojected"))
        if proj == raw:
            continue
        out["changed_after_collapsing_whitespace"] += 1
        d_proj, d_raw = edit_distance(ref, proj), edit_distance(ref, raw)
        out["edits_projected"] += d_proj
        out["edits_unprojected"] += d_raw
        out["helped" if d_proj < d_raw else "hurt" if d_proj > d_raw else "tied"] += 1
    return out


def score(rows: list[dict]) -> dict:
    from afrinorm.eval.metrics import compute_cer, compute_wer

    refs = [r["reference"] for r in rows]
    out = {}
    for name, key in (("projected", "hypothesis"), ("unprojected", "hypothesis_unprojected")):
        hyps = [r[key] for r in rows]
        out[name] = {
            "cer": compute_cer(refs, hyps), "wer": compute_wer(refs, hyps),
            "cer_whitespace_collapsed": compute_cer([collapse_whitespace(t) for t in refs],
                                                    [collapse_whitespace(t) for t in hyps]),
            "wer_whitespace_collapsed": compute_wer([collapse_whitespace(t) for t in refs],
                                                    [collapse_whitespace(t) for t in hyps]),
        }
    return out


def main() -> None:
    result = {"_about": ("Run plan #21, from the seeds 45-46 predictions. CER/WER as in the paper, "
                         "and with every whitespace run collapsed to one plain space. Produced by "
                         "scripts/projection_on_off.py."),
              "source": PREDICTIONS.relative_to(ROOT).as_posix(), "languages": {}}
    for lang in LANGS:
        entry = {"seeds": {}}
        for seed in SEEDS:
            path = PREDICTIONS / f"{lang}_seed{seed}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if seed == SEEDS[0]:
                entry["whitespace_in_reference"] = whitespace_inventory([r["reference"] for r in rows])
                entry["whitespace_in_input"] = whitespace_inventory([r["input"] for r in rows])
                entry["rows_whose_whitespace_differs_input_vs_reference"] = sum(
                    [c for c in r["input"] if c.isspace()] != [c for c in r["reference"] if c.isspace()]
                    for r in rows)
                entry["n_test"] = len(rows)
            entry["seeds"][seed] = {**score(rows), "sentences": sentence_effects(rows)}
        result["languages"][lang] = entry
        s = entry["seeds"]
        print(f"{lang}: CER proj/unproj " + ", ".join(
            f"s{seed} {s[seed]['projected']['cer']:.4f}/{s[seed]['unprojected']['cer']:.4f}"
            f" (ws-collapsed {s[seed]['projected']['cer_whitespace_collapsed']:.4f}/"
            f"{s[seed]['unprojected']['cer_whitespace_collapsed']:.4f})" for seed in SEEDS))
        print(f"     reference whitespace {entry['whitespace_in_reference']}, "
              f"input {entry['whitespace_in_input']}; seed 45 sentences {s[SEEDS[0]]['sentences']}")
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
