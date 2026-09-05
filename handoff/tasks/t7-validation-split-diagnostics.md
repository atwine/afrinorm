# T7 — Redo truncation/case-artifact diagnostics on the validation split, not test

**Difficulty:** hard (Kaggle). **Follows the Tier 3 split — read
[`../TIER3_PROTOCOL.md`](../TIER3_PROTOCOL.md) before starting.** You write and prepare the
Kaggle kernel script in your worktree; you do **not** run `kaggle kernels push` or anything
else that talks to Kaggle's API. When your script is ready, mark the row `done` with a report
saying "script ready for Claude to run" — Claude reviews it, runs it, and reports the real
numbers back.

## Background

`docs/design.html` Section 9 / Phase 1.5 flags this, currently unfixed:

> Redo the `max_length`/truncation/case-artifact diagnostics on the **validation** split, not
> test — test was used for these decisions this round, which needs correcting before any
> number is reported as final. This includes the case-artifact conclusions themselves, which
> were measured against now-superseded (suppressed) DER numbers and may not hold at the new,
> much lower error rates.

Every diagnostic this project has run so far (`scripts/kaggle/rescore/`,
`scripts/kaggle/rescore_no_ngram/`) scored against each language's **test** split. That's a
methodology problem: decisions like "raise `max_length`" or "the case artifact is a minor
factor" were made by looking at test-set results, which risks tuning conclusions to the exact
data being used to report final numbers. The fix is to re-run the same diagnostics against
**validation**, and see whether the same conclusions hold.

## What to do

Write a new Kaggle kernel script, `scripts/kaggle/validation_diagnostics/` (new directory,
`validation_diagnostics.py` + `kernel-metadata.json`, matching the structure of every existing
`scripts/kaggle/*/` directory).

1. **Read `scripts/kaggle/rescore_no_ngram/rescore_no_ngram.py` in full first** — this new
   script is very close to it, just on a different split and covering all 5 languages instead
   of 3. Reuse its `select_checkpoint()` function's exact logic (sorted, source-slug-aware,
   loud fallback warning) rather than reimplementing it — this project had a real
   checkpoint-selection bug before that function existed.
2. Each language's current best checkpoint is saved in a different Kaggle kernel's output.
   Attach all 5 as `kernel_sources` in `kernel-metadata.json`:
   - `wol` → `atwine/afrinorm-train` (`max_length=256`)
   - `yor` → `atwine/afrinorm-train-yor-fix` (`max_length=512`)
   - `fon` → `atwine/afrinorm-train-fon-fix` (`max_length=512`)
   - `ibo` → `atwine/afrinorm-train-ibo-bbj-fix` (`max_length=512`)
   - `bbj` → `atwine/afrinorm-train-bbj-fix2` (`max_length=512`)

   Also set `"dataset_sources": ["atwine/afrinorm-code"]` and
   `"machine_shape": "NvidiaTeslaT4"` (never leave this to Kaggle's default — see
   `TIER3_PROTOCOL.md` for why).
3. For each language: load its checkpoint, call `afrinorm.data.afriadr.load_split(lang,
   "validation")` (not `"test"`), generate predictions with **no explicit `no_repeat_ngram_size`
   or `enforce_skeleton` override** — let `generate_predictions` use its own current defaults
   (0 and `True` respectively), since this is measuring *current* behavior, not reproducing a
   historical number.
4. Compute and report, per language:
   - Full `afrinorm.eval.metrics.evaluate_all` scores.
   - `compute_truncation_rate` (already exists — don't reimplement it).
   - The case-artifact classification from `scripts/kaggle/rescore/rescore.py`'s
     `classify_spans`/`casefold_der` functions — reuse that logic (or import-equivalent
     pattern; it's currently defined inline in that script, not in the shared library, so
     either copy the exact function or, if you think it's worth centralizing into
     `afrinorm.eval.metrics`, say so in your report rather than doing it silently as a side
     effect of this task).
5. Write results to `/kaggle/working/validation_diagnostics_results.json`, one entry per
   language, with enough fields to directly compare against the equivalent test-split numbers
   already in `PHASE1_TRAINING_RESULTS.md` and `results/rescore_no_ngram.json` /
   `results/rescore_case_artifact.json`.

## Local tests (no Kaggle needed for this part)

Nothing in this script should need a real model to unit test — the case-artifact
classification and truncation-rate logic are pure functions over strings. If you write any new
helper function (rather than purely reusing existing ones), add tests for it following the
hand-computed-expected-value convention in `tests/test_metrics.py`.

## Done means (for your part — the agent's part)

- `scripts/kaggle/validation_diagnostics/validation_diagnostics.py` and its
  `kernel-metadata.json` exist, follow the patterns above, and would plausibly run correctly
  on Kaggle (you can't verify this yourself — that's Claude's part).
- Any new pure-Python helper function has tests; `ruff check .` and local `pytest` (for
  anything testable locally) pass.
- Your `TASKS.md` report says clearly: "script ready for Claude to run on Kaggle" — not
  "done" in the sense of having real numbers, since you don't have those yet.
