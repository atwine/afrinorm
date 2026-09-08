# T11 — Find a real, consistently-diacritized data source for Bambara and Twi

**Difficulty:** medium. **No GPU/Kaggle needed** — this is data research + pipeline work, same
tier as T1-T6/T10. **Files touched:** a new loader module in `src/afrinorm/data/` (or extend
`mafand_mt.py` if the new source is used the same way), possibly new language config fields,
plus tests.

## Background — read this first, it's the whole point of the task

T10 built a training pipeline for Bambara (`bam`) and Twi (`twi`) sourced from MAFAND-MT. The
pipeline itself worked with zero code changes (the actual language-agnostic claim held). But
the real training run (`scripts/kaggle/train_ext/`, see `PHASE1_TRAINING_RESULTS.md`'s "Phase
2" section and `results/train_ext.json`) found that **86% of `bam` and 99.9% of `twi`'s real
MAFAND-MT test sentences already had zero diacritics** — the source text was already-informal,
undiacritized real-world writing, not the consistently-marked text AfriADR (Masakhane's own
curated benchmark) provided. Stripping marks that were never there taught the model nothing.

**This is the exact lesson T11 exists to act on**: not every parallel-text corpus's "clean"
side is reliably diacritized. Before building any training pairs from a new source, you must
directly verify how much of it actually carries diacritics — the same check that would have
caught this before spending Kaggle GPU time on it.

## What to do

1. **Find real candidate sources for Bambara and Twi**, prioritizing sources built for literacy
   /human-authored, human-edited text (more likely to be consistently marked than casual web
   text) — start from these, verified to exist during initial research for this task, but
   re-verify their actual content and access method yourself, don't trust this list blindly:
   - `sil-ai/bloom-speech` on HuggingFace (Bloom Library-derived, 56 languages across 18
     families — check whether it actually includes Bambara/Twi, and whether its text field is
     human-authored literature or something else).
   - `bloomlibrary.org` directly, if the HuggingFace version doesn't pan out — it has its own
     API/OPDS feed for browsing/downloading books by language.
   - The African Storybook Initiative (`africanstorybook.org`) — same role as Bloom, already
     named as a candidate in `docs/design.html`'s dataset table.
   - Other real, existing datasets found during initial research (re-verify current existence
     and content before relying on them): `oza75/bambara-mt`, `ajesujoba/twi_text_c3` — note
     `twi_text_c3`'s own description mentions it mixes "clean texts and noisy texts with
     incorrect orthography," which is exactly the kind of red flag to check for explicitly, not
     assume away.
2. **For each real candidate you find, directly measure diacritic consistency before
   committing to it** — the check that was skipped for MAFAND-MT. Concretely: download a
   real sample (or the full text), and compute what fraction of sentences/lines contain at
   least one combining diacritic mark (reuse `afrinorm.eval.metrics._to_letter_units` or
   `afrinorm.data.mafand_mt.strip_diacritics`'s approach — don't reimplement). Report the real
   percentage for each candidate you check, the same way this brief reports MAFAND-MT's real
   86%/99.9% numbers. **A source where most sentences already have zero diacritics is not
   usable for this task, regardless of how good the text quality otherwise is** — say so
   plainly if that's what you find, rather than building a pipeline around it anyway.
3. **Once you've found a source that's actually consistently diacritized** (a reasonable bar:
   most sentences carry at least one real diacritic mark, not just an occasional outlier),
   build the loader following this project's established convention — one module per data
   source (see `afrinorm.data.mafand_mt` and `afrinorm.data.yad` for the pattern), producing
   `AfriADRExample`-shaped `(text, target)` pairs the same way every other loader does. Reuse
   `strip_diacritics`/`_to_letter_units` for the stripping step, don't reimplement.
4. **Update `configs/languages/bam.yaml` and `twi.yaml`** if the new source changes
   `source_corpus` or the `diacritic_inventory` — re-derive `diacritic_inventory` from the new
   source's real data, the same way T10 did for MAFAND-MT, not copied from the old config.
5. **If, after real research, no source clears the bar for one or both languages**, that's a
   legitimate finding to report, not a failure to force past — say so explicitly, with the real
   percentages you found for whatever you checked, so the next decision (try yet another
   source, or set these two languages aside for now) is made with real information.

## Tests

Follow this project's hand-computed-expected-value convention:
- The new loader's parsing logic, against a small real fixture from the actual source.
- Whatever diacritic-consistency-measurement function you write (if not already covered by
  reusing an existing one), tested against hand-picked strings with known expected fractions.

## Done means

- A real, verified diacritic-consistency percentage reported for every candidate source you
  actually checked (not just the one you ended up choosing) — this is the load-bearing
  deliverable, even more than the code.
- If a usable source was found: a working loader + tests + updated language configs, following
  this project's existing per-source-module convention.
- If no usable source was found for one or both languages: an honest report saying so, with the
  real numbers, rather than shipping a pipeline that repeats T10's mistake.
- `ruff check .` and `pytest` pass; no GPU/Kaggle interaction anywhere in this task.
