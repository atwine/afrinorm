# T10 — Phase 2 language extension: data pipeline for Ewe, Bambara, Twi

**Difficulty:** medium. **No GPU/Kaggle needed** — this is data + code work, same tier as
T1-T6. **Files touched:** `src/afrinorm/data/mafand_mt.py` (new), `configs/languages/ewe.yaml`,
`configs/languages/bam.yaml`, `configs/languages/twi.yaml` (new), plus tests.

## Background

Phase 1 proved AfriNorm's config-driven design works on the 5 languages AfriADR happened to
already provide as a pre-built benchmark. The actual claim this project makes is that the
method is **language-agnostic** — extending to a language nobody tuned the pipeline around
should require "a YAML config plus an aligned corpus, nothing else" (`docs/design.html`
Section 4.2). T10 is the real test of that claim. Three languages were picked deliberately to
diversify beyond the current 5 (Ghomálá', Fon, Igbo, Wolof, Yorùbá — mostly West/Central
African, Niger-Congo):

- **Ewe** — Gbe family, closely related to Fon (already covered). Tests transfer *within* a
  family the pipeline has partial exposure to.
- **Bambara** — Mande family, structurally unrelated to any of the current 5. Tests transfer
  to a genuinely different language family.
- **Twi (Akan)** — Kwa family like Yorùbá, but a different diacritic convention (tone marks +
  nasalization). Largest speaker population of the three — real-world relevance, not just a
  methodology check.

**This task is data pipeline only — no training, no Kaggle.** Training with the resulting data
is separate future work once this groundwork lands.

## Real numbers already confirmed (don't re-derive these, but do re-verify before relying on them)

Source: `masakhane-io/lafand-mt` (MAFAND-MT), `data/json_files/<pair>/{train,dev,test}.json`,
already cited in `docs/design.html`'s dataset table as the "coverage extension" source beyond
AfriADR's five. Confirmed via GitHub's Contents API (raw.githubusercontent.com direct fetches
hit transient CDN errors during this research — use the Contents API, not raw fetches, if you
hit the same issue):

| Language | Pair folder | Train | Dev | Test | Total |
|---|---|---|---|---|---|
| Twi | `en-twi` | 3,337 | 1,284 | 1,500 | 6,121 |
| Bambara | `fr-bam` | 3,013 | 1,500 | 1,500 | 6,013 |
| Ewe | `fr-ewe` | 2,026 | 1,414 | 1,563 | 5,003 |

All three land inside AfriADR's existing per-language range (~2,200-7,800 train sentences), so
none of them is a data-starved outlier.

## The real technical problem: this project has never built a diacritic-stripping function

**Important, non-obvious point**: AfriADR came *pre-stripped* by Masakhane — this project's
existing code has only ever needed to *score* diacritic differences (`_to_letter_units` in
`afrinorm/eval/metrics.py`), never *create* the undiacritized side of a training pair from
clean text. MAFAND-MT gives you the clean, fully-diacritized target sentence only (it's a
translation dataset, English/French ↔ target language) — you have to mechanically strip the
diacritics yourselves to build the `(undiacritized, diacritized)` pairs AfriADR-style training
needs, same method `docs/design.html` already describes Masakhane having used to build AfriADR
itself.

**Do not reimplement base/marks decomposition from scratch.** Reuse
`afrinorm.eval.metrics._to_letter_units` (NFD-decomposes text into `LetterUnit(base,
diacritics)` objects — read it in full, plus its docstring's whitespace/malformed-input
handling notes, both real edge cases already found and fixed once). Stripping is then
trivially: join every unit's `.base`, NFC-normalize the result. Put this as a small, tested,
reusable function (e.g. `strip_diacritics(text: str) -> str`) — probably belongs in
`afrinorm/eval/metrics.py` next to `_to_letter_units`, or in the new `mafand_mt.py` module if
you think it's more logically a data-prep concern than an eval concern; make a call and say why
in your report, don't agonize over it.

## What to do

1. **One shared loader module**, `src/afrinorm/data/mafand_mt.py`, not three separate ones —
   all three languages come from the same dataset/format, same convention as
   `afrinorm.data.afriadr` serving all 5 AfriADR languages from one module. Parse MAFAND-MT's
   JSON-Lines format (`{"translation": {"<src_lang>": "...", "<tgt_lang>": "..."}}` — confirm
   the exact key names per language pair directly, they may not be uniform across pairs, e.g.
   `"en"`/`"twi"` vs `"fr"`/`"bam"` vs `"fr"`/`"ewe"` — don't assume without checking each one).
   For each split, extract the target-language sentence, strip diacritics to build the source
   side, and produce the same `(text, target)` pair shape `afrinorm.data.afriadr.AfriADRExample`
   already uses (mirror that dataclass or reuse it directly — this project's convention is one
   loader module per dataset source, sharing the same example shape).
2. **Three language configs** (`configs/languages/ewe.yaml`, `bam.yaml`, `twi.yaml`), following
   `configs/languages/TEMPLATE.yaml`'s schema exactly (same as every existing language config).
   **`diacritic_inventory` must be derived from actually inspecting the real MAFAND-MT text for
   each language** — the exact combining marks that appear in real Ewe/Bambara/Twi text, not
   assumed from a linguistics reference. This project has a hard rule about this (see how every
   existing AfriADR config was built) — don't skip it.
3. **Tests**, following this project's hand-computed-expected-value convention
   (`tests/test_metrics.py`, `tests/test_afriadr.py` if it exists, `tests/test_byt5.py`):
   - `strip_diacritics`: a handful of real Twi/Bambara/Ewe example strings (pull them directly
     from the real MAFAND-MT data you're already fetching) with hand-verified expected stripped
     output.
   - The MAFAND-MT JSONL parser: test against a small fixture matching the real format,
     including whatever key-name differences you find across the three language pairs.
   - Each language config: validates against the existing config-loading code
     (`afrinorm.data.config`) the same way the 5 AfriADR configs already do.

## Done means

- `src/afrinorm/data/mafand_mt.py` loads real train/dev/test data for all three languages,
  producing `(text, target)` pairs in the same shape the rest of the pipeline already expects.
- `strip_diacritics` (or equivalent) is a small, separately tested, reusable function — not
  inlined into the loader where it can't be tested on its own.
- Three new language configs exist, pass `afrinorm.data.config`'s existing validation, and have
  a `diacritic_inventory` derived from real inspection, not assumption.
- `ruff check .` and `pytest` pass; no GPU/Kaggle interaction anywhere in this task.
- Your report states clearly: the exact key names found per language pair (if they differ),
  where you put `strip_diacritics` and why, and anything about MAFAND-MT's real data that
  surprised you (encoding quirks, missing fields, anything worth flagging the way this
  project's history shows real data always has at least one surprise).
