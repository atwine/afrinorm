# T4 — Implement skeleton-preserving projection at inference

**Difficulty:** medium. **Needs GPU/Kaggle/API:** no — implement and test with plain strings
and the existing tiny/synthetic test patterns; no real model or Kaggle run needed.
**Files touched:** `src/afrinorm/models/byt5.py` (or a new small module it calls), plus tests.

## Background

Every language config carries `skeleton_preserving: true`, but no code actually enforces it.
`docs/design.html` Section 9 (audit findings) flags this as critical (search for
`"Skeleton preservation was a hard constraint"`):

> Every language config carries `skeleton_preserving: true`; no training or inference code
> reads it. Result: `skeleton_violation_rate` is 90-97% after training [note: since fixed to
> under 10% by the `no_repeat_ngram_size` fix — see `PHASE1_TRAINING_RESULTS.md` — but the
> residual violations are still unaddressed], and CER can be worse than doing nothing.
>
> Why: a restorer that scores worse than leaving text alone isn't deployable — fixable at
> inference time via alignment-based projection, without retraining.

"Skeleton" means the sequence of base letters with diacritics stripped — e.g. `"Sugbon"` is
the skeleton of `"Ṣùgbọ́n"`. A "skeleton violation" is when the model's output has a
*different* base-letter skeleton than the input (it changed, added, or dropped a base letter,
not just its diacritics) — a strictly worse failure mode than just getting a diacritic wrong,
since the project promises to restore diacritics, not rewrite the text.

## What to do

Implement a projection step that runs **after** `generate_predictions` produces raw model
output, and **before** that output is returned to the caller:

1. Align the model's output to the **original input** on base letters (not the reference —
   this runs at real inference time, when there is no reference). The project's eval harness
   already does exactly this kind of base-letter alignment for scoring — read
   `_to_letter_units` and the `SequenceMatcher(a=ref_bases, b=hyp_bases, autojunk=False)`
   pattern in `src/afrinorm/eval/metrics.py` (`_diacritic_stats_for_pair`) closely; you are
   reusing the same idea, input-vs-output instead of reference-vs-hypothesis.
2. Where the model's output base letter matches the input's base letter at an aligned
   position, keep the model's diacritics for that letter (that's the whole point — the model's
   diacritic *guess* is what you want).
3. Where they don't align (the model changed/added/dropped a base letter), fall back to the
   **input's own base letter with no diacritic** for that position, rather than trusting
   whatever the model produced there — this is the actual "skeleton-preserving" guarantee:
   the output's base-letter skeleton is guaranteed identical to the input's, by construction,
   never just "usually."
4. Add this as a new function (e.g. `project_to_skeleton(input_text: str, model_output: str) ->
   str`) in `src/afrinorm/models/byt5.py`, and wire it into `generate_predictions` behind a
   new parameter `enforce_skeleton: bool = True`.

   **Decision (resolved 2026-09-04, no longer blocking):** default `True`. This project
   already has a precedent for exactly this situation — when `no_repeat_ngram_size`'s default
   was changed from 3 to 0 after it was found to be actively harmful, the *library* default
   became the corrected behavior, and any Kaggle script that needs to exactly reproduce an
   already-published number (in `PHASE1_TRAINING_RESULTS.md`) pins the old value explicitly
   with a comment explaining why — see `train_yor_fix.py`, `train_fon_fix.py`,
   `train_smoke.py` for the exact pattern to follow if you also want to retrofit any existing
   `scripts/kaggle/*.py` callers, but retrofitting those callers is NOT part of this task's
   scope — just implement the function and the parameter correctly, defaulting to `True`, and
   document this same reasoning in `generate_predictions`' docstring (matching how the
   `no_repeat_ngram_size` docstring in that same file explains its own default's history).

## Tests

Follow the existing test style in `tests/test_byt5.py` and `tests/test_metrics.py` — every
expected value is hand-computed, not copied from a real model run. Write tests with plain
Python strings simulating model output, no real model needed:

- Model output skeleton matches input exactly → output unchanged (diacritics kept as-is).
- Model output drops/changes one base letter → that position falls back to the input's base
  letter with no diacritic, everything else unchanged.
- Empty input / empty model output → doesn't crash.
- A model output that's a different *length* in base letters than the input (e.g. truncated)
  → still produces a result whose skeleton matches the input, not a crash or silent
  truncation of the guarantee.

## Done means

- `project_to_skeleton` (or whatever you name it) has a clear docstring explaining the
  guarantee it provides and why (cite the audit finding above, same as other fixes in this
  codebase cite their originating finding — see how `no_repeat_ngram_size`'s docstring in
  `byt5.py` does this).
- New tests pass, and the full existing suite (`pytest`) still passes.
- `ruff check .` is clean.
- If wiring this into `generate_predictions` changes its default behavior for existing
  callers (the Kaggle training/rescoring scripts), say so explicitly in your status report —
  don't let that be a silent surprise.
