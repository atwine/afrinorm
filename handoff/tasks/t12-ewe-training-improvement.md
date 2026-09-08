# T12 — Improve the Ewe training result (T10 follow-up)

**Difficulty:** medium. **Follows the Tier 3 split — read
[`../TIER3_PROTOCOL.md`](../TIER3_PROTOCOL.md) before starting.** You write/update the training
script in your worktree; Claude reviews it, then runs it on Kaggle. **Files touched:**
`scripts/kaggle/train_ext/` (extend the existing script, don't fork a new one), plus tests.

## Background

The first real Phase 2 training run (`results/train_ext.json`, write-up in
`PHASE1_TRAINING_RESULTS.md`'s "Phase 2" section) trained on 3 new languages. Two (`bam`,
`twi`) turned out to have almost no real diacritic signal in their source data — a data problem,
not a training problem (see T11 for the follow-up on that). **`ewe` is different**: 63% of its
test sentences carry real diacritics, and training did move the number (DER 1.0 → 0.87,
diacritic F1 0.0 → 0.21) — but it's a weak result compared to how Phase 1's smaller AfriADR
languages (e.g. `fon`, similar data scale) performed. This task is about giving `ewe` a real,
stronger attempt, now that we know it has genuine signal worth training on.

## What to do

Two concrete, well-motivated levers to try — both build on capabilities this project already
has, don't invent a new approach:

1. **Switch checkpoint selection from validation loss to CER**, using the `TrainConfig.
   metric_for_best_model` option T9 already added to `afrinorm.models.byt5` (see
   `build_compute_metrics`). `train_ext.py` currently doesn't set this, so `ewe`'s current
   checkpoint was picked by loss, not by how well it actually restores diacritics — exactly the
   mismatch T9's own reasoning describes (loss and diacritic quality can diverge on an
   imbalanced byte-level vocabulary). This is a one-line config change, already-tested
   machinery — verify the wiring with a quick local check (no real training needed, same as
   T9's own tests) before assuming it just works.
2. **More epochs.** `ewe`'s effective training signal is smaller than its raw example count
   suggests (only 63% of examples carry real diacritics) — 5 epochs (Phase 1's proven value for
   AfriADR-scale data) may not be enough here. Try a higher epoch count (propose and justify a
   specific number, e.g. 10 or 15 — don't just guess round numbers without reasoning) and note
   the tradeoff explicitly: more epochs is more Kaggle GPU time for one already-small language,
   so this needs to be a deliberate, reasoned choice in your report, not silently maximized.

Structure this as `ewe`-only in `scripts/kaggle/train_ext/train_ext.py`'s existing language-
subset mechanism (`LANGUAGES_TO_TRAIN`, already supports narrowing to one language, e.g. via the
same edit-the-hardcoded-default pattern used for the `twi`/`bam` retry) rather than forking a
new script — this is the same training pipeline, just different hyperparameters for one
language, and duplicating the whole script for that would violate this project's established
"one script per real variation, not per hyperparameter tweak" convention.

## Tests

- If you add any new pure logic (e.g., a hyperparameter-selection helper), test it the same
  hand-computed way this project's other tests do.
- No real training needed to verify the `metric_for_best_model="cer"` wiring works — T9's own
  `test_tiny_end_to_end_eval_with_compute_metrics_wired_in` test in `tests/test_byt5.py` is the
  pattern to follow if you want an equivalent check for this specific config combination.

## Done means (for your part)

- `train_ext.py` (or a clearly-scoped extension of it) trains `ewe` with CER-based checkpoint
  selection and your chosen, justified epoch count.
- Your report states clearly: the epoch count you chose and why, and confirms the
  `metric_for_best_model="cer"` wiring was verified before assuming it works (not just copied
  from T9 and trusted).
- `ruff check .` and `pytest` (everything testable without a real model) pass.
- You have **not** run `kaggle kernels push` — Claude runs the real training once your script
  is reviewed. Note in your report that this will likely queue behind T9's in-progress Kaggle
  run (3-seed reruns, ~17-18 GPU-hours), not run immediately.
