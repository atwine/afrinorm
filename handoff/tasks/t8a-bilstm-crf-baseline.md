# T8a — Train a BiLSTM-CRF baseline

**Difficulty:** hard (training, but small). **Try locally first, Kaggle is the fallback —
read the "Where this runs" section below before starting.** **Files touched:** a new
`src/afrinorm/baselines/` package (or similar), `scripts/kaggle/bilstm_crf_baseline/` (kept
ready even if the real run happens locally), `pyproject.toml`, plus tests.

## Background

`PHASE1_TRAINING_RESULTS.md` and `docs/design.html` Section 4.1/4.3 both flag the same gap:
AfriNorm's ByT5 numbers (DER 0.06–0.39 across 5 languages) have no baseline to compare against.
Nobody knows whether that range is "good" without a simpler reference point. See
[GitHub issue #5](https://github.com/atwine/afrinorm/issues/5) for the full request — this
brief covers only its first item, the BiLSTM-CRF baseline.

BiLSTM-CRF is the standard prior-generation approach for this kind of sequence-labeling task:
a bidirectional LSTM produces per-character features, a CRF layer on top predicts the best
overall label sequence (as opposed to picking each label independently). It's expected to lose
to the fine-tuned ByT5 model — the point isn't to win, it's to give the results table a
credible floor to measure against.

## Scope for this round

**Only `ibo` and `yor`** — AfriADR's two largest-data languages, and the two with the
cleanest final ByT5 numbers (0.060 and 0.096 DER respectively). If this lands cleanly, adding
the other 3 languages later is a config change to the same script, not a redo. Don't
pre-emptively build for all 5 — that's over-scoping this round.

## Approach

Frame this as per-character tagging: for each base character in the undiacritized input,
predict which diacritic mark (if any) it should carry, using the same base/marks decomposition
`afrinorm.models.byt5._letter_units` already does. **Read that function first** (and its
sibling `_to_letter_units` in `afrinorm.eval.metrics`) — you want the same NFD base-character +
combining-marks split, not a different tokenization, so results are comparable apples-to-apples
with the ByT5 numbers.

1. **Data**: reuse `afrinorm.data.afriadr.load_split(lang, split)` — same train/validation/test
   splits the ByT5 model used, no separate data prep needed.
2. **Labels**: for each base character position, the label is the (possibly empty) combining-mark
   string that should follow it — decide a label vocabulary from the training data's observed
   mark combinations per language (don't hardcode a fixed diacritic set; different languages use
   different marks).
3. **Model**: character-embedding → BiLSTM → CRF. For the CRF layer, add a small, well-established
   dependency rather than hand-rolling a CRF implementation — `pytorch-crf` (a widely used, thin
   PyTorch CRF layer with a permissive license) is a reasonable choice; if you pick something
   else, say why in your report. Add it as a new `baselines` optional-dependency group in
   `pyproject.toml` (matching the existing `api`/`dev`/`kaggle` groups), not to the core
   `dependencies` list — a baseline comparison model isn't a runtime dependency of the main
   package.
4. **Training script**: put the trainable code in `src/afrinorm/baselines/bilstm_crf.py` (a
   `train_bilstm_crf(lang, ...)` function analogous in shape to
   `afrinorm.models.byt5.train_byt5`, but you don't need to match its signature exactly — this
   is a different model family). Keep it CPU-friendly: no `fp16`, no CUDA-only ops — this
   should be trainable on a laptop CPU in a reasonable time given how small BiLSTM-CRF is
   compared to ByT5.
5. **Eval**: after training, generate predictions on the test split and score with
   `afrinorm.eval.metrics.evaluate_all` — the exact same function the ByT5 numbers were scored
   with, so the comparison is apples-to-apples. Report the full metric suite, not just DER.

## Where this runs

This is a genuine judgment call the user made explicitly: **try running this on a local CPU
first, before touching Kaggle.** BiLSTM-CRF is small enough that this is plausible, unlike the
ByT5 fine-tuning runs. Concretely:

- Write `src/afrinorm/baselines/bilstm_crf.py` so it runs standalone (no Kaggle-specific code)
  and can be invoked from a plain Python script or a small `scripts/train_bilstm_crf_local.py`
  entry point.
- Also write the Kaggle fallback (`scripts/kaggle/bilstm_crf_baseline/bilstm_crf_baseline.py` +
  `kernel-metadata.json`, following the pattern in `TIER3_PROTOCOL.md` and any sibling
  `scripts/kaggle/*/` directory) — **but do not run it.** Claude will try your local script
  first; the Kaggle version is only used if local CPU training turns out to be impractically
  slow.
- You do **not** need to actually run the training end-to-end yourself if it's slow on your own
  machine — that's fine. What matters is that the code is correct and would run; Claude will do
  the actual training run (locally or on Kaggle) and report real numbers back.

## Tests

Follow the hand-computed-expected-value convention in `tests/test_byt5.py`/`tests/test_metrics.py`:

- The base/marks label-extraction step, tested on a few short hand-written strings with known
  expected (base, label) pairs.
- Label-vocabulary construction from a tiny synthetic dataset (a handful of examples), checking
  the vocabulary is exactly what you'd expect.
- Anything you can meaningfully test without a real trained model — the model architecture
  itself doesn't need a "does it learn" test, just "does it run and produce output of the right
  shape" on a tiny synthetic batch.

## Done means (for your part)

- `src/afrinorm/baselines/bilstm_crf.py` exists, is CPU-runnable, and reuses
  `afrinorm.data.afriadr`/`afrinorm.eval.metrics` rather than reimplementing data loading or
  scoring.
- The Kaggle fallback script + `kernel-metadata.json` exist and follow `TIER3_PROTOCOL.md`'s
  checklist, but you have **not** run `kaggle kernels push`.
- New tests pass, `ruff check .` is clean, `pyproject.toml`'s new `baselines` group is correctly
  formed.
- Your `TASKS.md` report says clearly whether you were able to smoke-test a tiny local training
  run yourself (even a few steps, not full convergence) or not, and why.
