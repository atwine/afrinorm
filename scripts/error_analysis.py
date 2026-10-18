"""Run plan #20: where the ByT5 model's diacritic errors come from, from the
seeds 45-46 test predictions (results/gpu/0004-seeds-45-46/predictions). The
paper's focus is bbj and fon; all five languages are computed for contrast.

Word level. Each test word is put in one of three groups by how its
undiacritized form appears in the training split:
  unseen      the form never occurs in training,
  one form    it occurs, always with the same diacritized spelling,
  ambiguous   it occurs with two or more diacritized spellings.
A word counts as wrong when the scored (projected) output differs from the
reference word. This separates "too little data" (unseen words) from genuine
lexical ambiguity, the two mechanisms Section 6 discusses. For ambiguous words
we also record whether the reference is the training set's most frequent
spelling, and whether the model picked that spelling.

Mark level. Each aligned letter (same base letter in reference and output, which
skeleton projection guarantees) is correct, missed (reference has marks, output
none), added (output has marks, reference none) or swapped (both have marks,
different ones). Counts are kept per combining mark.

Whitespace is collapsed before splitting into words (see projection_on_off.py
for the U+00A0 artifact).

Read the numbers with these limits (from the 2026-10-18 review):
  * A "word" is a whitespace token, punctuation and capitals included, so "kpɔ,"
    and "kpɔ" are different forms. With punctuation stripped and lower-cased,
    bbj's unseen share falls from 16.5% to 13.6% of words (23.4% to 19.8% of
    errors) and fon's from 12.6% to 10.4%. The ordering of the groups holds.
  * "Most frequent spelling" breaks ties by first appearance: 510 of bbj's 14,933
    ambiguous tokens (3.4%) have a tied top spelling.
  * Word level counts words whose base letters differ from the reference; mark
    level skips those rows. That is about 2.6% of wol's word errors (data noise,
    not diacritics) and none for bbj, fon or ibo.

Writes results/error_analysis.json. Run from the repo root:
    python scripts/error_analysis.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PREDICTIONS = ROOT / "results" / "gpu" / "0004-seeds-45-46" / "predictions"
OUTPUT = ROOT / "results" / "error_analysis.json"
LANGS = ("bbj", "fon", "ibo", "wol", "yor")
SEEDS = (45, 46)
WHITESPACE = re.compile(r"\s+")
GROUPS = ("unseen", "one_form", "ambiguous")


def words(text: str) -> list[str]:
    return WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip().split(" ")


def strip_marks(word: str) -> str:
    return unicodedata.normalize(
        "NFC", "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c)))


def has_marks(word: str) -> bool:
    return any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", word))


def training_lexicon(train_targets: list[str]) -> dict[str, collections.Counter]:
    """undiacritized form -> Counter of diacritized spellings seen in training."""
    lexicon: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for target in train_targets:
        for word in words(target):
            lexicon[strip_marks(word)][word] += 1
    return lexicon


def group_of(form: str, lexicon: dict) -> str:
    spellings = lexicon.get(form)
    if not spellings:
        return "unseen"
    return "one_form" if len(spellings) == 1 else "ambiguous"


def word_level(rows: list[dict], lexicon: dict) -> dict:
    stats = {g: {"words": 0, "wrong": 0, "words_with_marks": 0, "wrong_with_marks": 0}
             for g in GROUPS}
    ambiguous = {"reference_is_most_frequent": 0, "reference_is_most_frequent_and_correct": 0,
                 "reference_is_other_and_correct": 0, "reference_is_other": 0,
                 "model_picked_most_frequent_when_wrong": 0, "wrong": 0}
    skipped_rows = 0
    for row in rows:
        ref_words, hyp_words = words(row["reference"]), words(row["hypothesis"])
        if len(ref_words) != len(hyp_words):
            skipped_rows += 1
            continue
        for ref, hyp in zip(ref_words, hyp_words, strict=True):
            form = strip_marks(ref)
            group = group_of(form, lexicon)
            wrong = ref != hyp
            s = stats[group]
            s["words"] += 1
            s["wrong"] += wrong
            if has_marks(ref):
                s["words_with_marks"] += 1
                s["wrong_with_marks"] += wrong
            if group == "ambiguous":
                top = lexicon[form].most_common(1)[0][0]
                if ref == top:
                    ambiguous["reference_is_most_frequent"] += 1
                    ambiguous["reference_is_most_frequent_and_correct"] += not wrong
                else:
                    ambiguous["reference_is_other"] += 1
                    ambiguous["reference_is_other_and_correct"] += not wrong
                if wrong:
                    ambiguous["wrong"] += 1
                    ambiguous["model_picked_most_frequent_when_wrong"] += hyp == top
    total_words = sum(s["words"] for s in stats.values())
    total_wrong = sum(s["wrong"] for s in stats.values())
    # Model-free: how often the reference needs a spelling other than training's majority one.
    ambiguous["share_of_all_words_needing_a_non_majority_spelling"] = (
        ambiguous["reference_is_other"] / total_words if total_words else 0.0)
    ambiguous["share_of_ambiguous_words_needing_a_non_majority_spelling"] = (
        ambiguous["reference_is_other"] / stats["ambiguous"]["words"] if stats["ambiguous"]["words"] else 0.0)
    for s in stats.values():
        s["share_of_words"] = s["words"] / total_words if total_words else 0.0
        s["error_rate"] = s["wrong"] / s["words"] if s["words"] else 0.0
        s["share_of_all_errors"] = s["wrong"] / total_wrong if total_wrong else 0.0
    return {"groups": stats, "ambiguous_detail": ambiguous, "rows_skipped_word_count_mismatch": skipped_rows,
            "words": total_words, "wrong": total_wrong}


def mark_name(mark: str) -> str:
    return unicodedata.name(mark, f"U+{ord(mark):04X}").replace("COMBINING ", "").lower()


def mark_level(rows: list[dict]) -> dict:
    from afrinorm.eval.metrics import _to_letter_units

    counts = collections.Counter()
    missed, added, swapped = collections.Counter(), collections.Counter(), collections.Counter()
    skipped_rows = 0
    for row in rows:
        ref_units = [u for u in _to_letter_units(row["reference"]) if u.base != " "]
        hyp_units = [u for u in _to_letter_units(row["hypothesis"]) if u.base != " "]
        if [u.base for u in ref_units] != [u.base for u in hyp_units]:
            skipped_rows += 1
            continue
        for ref, hyp in zip(ref_units, hyp_units, strict=True):
            if not ref.diacritics and not hyp.diacritics:
                continue
            if ref.diacritics == hyp.diacritics:
                counts["correct"] += 1
            elif not hyp.diacritics:
                counts["missed"] += 1
                missed.update(mark_name(m) for m in ref.diacritics)
            elif not ref.diacritics:
                counts["added"] += 1
                added.update(mark_name(m) for m in hyp.diacritics)
            else:
                counts["swapped"] += 1
                swapped["+".join(sorted(map(mark_name, ref.diacritics))) + " -> "
                        + "+".join(sorted(map(mark_name, hyp.diacritics)))] += 1
    return {"letters_with_marks_in_reference_or_output": sum(counts.values()), "outcomes": dict(counts),
            "missed_by_mark": dict(missed.most_common()), "added_by_mark": dict(added.most_common()),
            "top_swaps": dict(swapped.most_common(10)), "rows_skipped_skeleton_mismatch": skipped_rows}


def main() -> None:
    from afrinorm.data.afriadr import load_split

    result = {"_about": ("Run plan #20, from the seeds 45-46 predictions (projected output, the one the "
                         "paper scores). Word groups by how the undiacritized form appears in the "
                         "training split. Produced by scripts/error_analysis.py."),
              "source": PREDICTIONS.relative_to(ROOT).as_posix(), "languages": {}}
    for lang in LANGS:
        train = load_split(lang, "train")
        lexicon = training_lexicon([ex.target for ex in train])
        entry = {"train_examples": len(train), "train_word_forms": len(lexicon), "seeds": {}}
        for seed in SEEDS:
            path = PREDICTIONS / f"{lang}_seed{seed}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            entry["seeds"][seed] = {"word_level": word_level(rows, lexicon), "mark_level": mark_level(rows)}
        result["languages"][lang] = entry
        w, m = entry["seeds"][SEEDS[0]]["word_level"], entry["seeds"][SEEDS[0]]["mark_level"]
        print(f"{lang} (seed {SEEDS[0]}): " + "; ".join(
            f"{g} {w['groups'][g]['share_of_words']:.0%} of words, error {w['groups'][g]['error_rate']:.1%}, "
            f"{w['groups'][g]['share_of_all_errors']:.0%} of errors" for g in GROUPS))
        print(f"     marks: {m['outcomes']} | skipped rows w/m {w['rows_skipped_word_count_mismatch']}/"
              f"{m['rows_skipped_skeleton_mismatch']}")
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
