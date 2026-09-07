# T9 — Re-run all 5 languages with 3 seeds each; select checkpoints by a real diacritic metric

**Difficulty:** hard (Kaggle, the heaviest task attempted so far — 15 full training runs).
**Follows the Tier 3 split — read [`../TIER3_PROTOCOL.md`](../TIER3_PROTOCOL.md) before
starting.** You write/update the training script; Claude reviews it, then runs it on Kaggle,
almost certainly across multiple kernel pushes given the scale (see "GPU-quota risk" below).
**Files touched:** `src/afrinorm/models/byt5.py`, `scripts/kaggle/train_3seed/` (new), plus
tests.

## Background

Every one of this project's training runs so far has used a **single seed** per language, and
`Seq2SeqTrainer`'s `load_best_model_at_end` currently picks the best checkpoint by
**validation loss** — not by any diacritic-specific metric. `docs/design.html`'s Phase 1.5
roadmap and `PHASE1_TRAINING_RESULTS.md`'s "what this means going forward" both flag this:

> Re-run all 5 languages with 3 seeds instead of 1, reporting mean ± std, and switch
> `metric_for_best_model` from validation loss to a real diacritic metric (DER or CER) — the
> single-seed, loss-selected numbers from this round shouldn't be the ones that go in a paper.

Two independent problems, both real: (1) we don't know how much of the DER 0.06-0.39 spread
across languages is genuine linguistic difficulty versus random-initialization noise from
having trained each language exactly once; (2) picking the "best" checkpoint by loss doesn't
necessarily pick the checkpoint that's actually best at restoring diacritics — loss and DER can
diverge, especially on an imbalanced byte-level vocabulary where most bytes are always correct
(the base letters) and only the diacritic marks are hard.

## What to do

### 1. Real diacritic-metric model selection (`src/afrinorm/models/byt5.py`)

Add a `compute_metrics` callable that `Seq2SeqTrainer` can use during evaluation, and wire it
in behind a new, backward-compatible `TrainConfig` field:

- `Seq2SeqTrainer` already has `predict_with_generate=True` set (see `train_byt5`), so its eval
  loop already generates real text, not just loss — a `compute_metrics` function receives the
  raw token ids for those generations plus the eval labels (also token ids) and must decode
  both with the tokenizer before scoring.
- Score with `afrinorm.eval.metrics.compute_cer` (CER, not DER) for model selection —
  DER's `SequenceMatcher`-based alignment (see `_diacritic_stats_for_pair`) is comparatively
  expensive to run on every eval pass across 3 epochs × 5 languages × 3 seeds; CER is the
  standard, cheaper proxy used for this purpose in the literature this project already cites.
  If you disagree and want DER instead, that's a legitimate call — just say so explicitly in
  your report with the reasoning, don't switch silently.
- Add `metric_for_best_model: str = "loss"` to `TrainConfig` (default unchanged, so every
  existing caller — `train_all.py`, `train_yor_fix.py`, etc. — keeps its current behavior
  unless it opts in) and wire `compute_metrics`/`metric_for_best_model`/`greater_is_better`
  into `Seq2SeqTrainingArguments` only when a non-`"loss"` metric is requested.

### 2. Seed loop and aggregation

- Add a `seed` parameter sweep: for each language, train independently with 3 different seeds
  (pick and justify your own choice — e.g. `42, 43, 44`, or something else — document the
  reasoning in your report, don't just default silently).
- After all 3 seeds for a language finish, compute **mean and standard deviation** per metric
  (DER, CER, WER, BLEU, ChrF, diacritic precision/recall/F1) across the 3 runs. Write a small,
  testable aggregation function for this (not inlined in the Kaggle script) — pure input
  (`list[dict[str, float]]`) to output (`dict[str, dict[str, float]]` with `mean`/`std` per
  metric), so it's testable without any real training.

### 3. New Kaggle script: `scripts/kaggle/train_3seed/`

Follow `scripts/kaggle/train/train_all.py`'s structure closely (read it in full first) —
same incremental per-completion disk writes (this run is the most timeout-prone this project
has attempted; never buffer results to the end), same per-language try/except isolation, reuse
`cleanup_intermediate_checkpoints`. Extend the try/except to per-(language, seed) granularity —
one seed failing must not lose the other two seeds' results for that language, or any other
language's results.

### GPU-quota risk — flag this explicitly, don't assume it fits in one push

This is real, not a formality. `results/train_all_first_run_partial.json`'s own
`elapsed_minutes` field shows this project's 3 completed single-seed language runs took
**46, 73, and 93 minutes** each (~70 min average). 15 runs (5 languages × 3 seeds) at that
average is **roughly 17-18 GPU-hours** — plausibly within Kaggle's weekly free-tier quota
*in total*, but almost certainly **beyond a single kernel session's runtime limit**, meaning
this needs to be split across multiple `kaggle kernels push` calls (e.g. one push per language,
or batched by seed) rather than one script that tries to do everything in one session.

**Your part**: design `train_3seed/`'s script so it can be invoked for a *subset* of
languages/seeds (a CLI-style config at the top of the script, or an env var, following whatever
pattern feels least fragile) rather than hardcoding "all 5 languages, all 3 seeds, one run" —
this is what makes splitting the work across multiple Kaggle sessions possible without editing
the script each time. State your own estimate and reasoning about how many pushes this will
realistically take in your report; Claude will handle the actual multi-session scheduling.

## Tests

- `compute_metrics`-equivalent decode+score logic: hand-computed test with tiny fake token-id
  sequences and a small mocked tokenizer (follow `tests/test_byt5.py`'s existing mocking
  convention — don't load a real model for this).
- The mean/std aggregation function: hand-computed expected values across a few fake
  per-seed score dicts.
- `TrainConfig`'s new field defaults to `"loss"` and doesn't change behavior for a call that
  doesn't pass it — a regression test, not just a new-feature test.

## Done means (for your part)

- `TrainConfig`'s new `metric_for_best_model` field is backward-compatible; every existing
  Kaggle script that calls `train_byt5` without it keeps behaving exactly as before.
- `scripts/kaggle/train_3seed/` exists, supports running a language/seed subset, follows
  `TIER3_PROTOCOL.md`'s checklist, and you have **not** run `kaggle kernels push`.
- Your report states clearly: which metric you chose for selection and why, your seed choice
  and why, and your own GPU-quota-fit estimate (how many Kaggle pushes this will likely need).
