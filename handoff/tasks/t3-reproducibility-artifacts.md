# T3 — Reproducibility artifacts: committed `results/` directory + pinned `requirements-kaggle.txt`

**Difficulty:** simple. **Needs GPU/Kaggle/API:** no (this is about organizing/committing
artifacts that already exist locally or pinning versions already used — no new training).
**Files touched:** new `results/` directory, new `requirements-kaggle.txt`, `README.md`.

## Background

`docs/design.html` Section 9 (audit findings) flags this, currently unfixed (search for
`"Reproducibility artifacts are thin"`):

> Per-run results JSON isn't committed systematically (only one partial file survives so far),
> the Kaggle environment is unpinned, and there's no lockfile.

## What to do

### 1. A committed `results/` directory

- Create `results/` at the repo root, with one JSON file per completed training/rescoring
  run, named clearly, e.g. `results/train_all_wol_yor.json`, `results/rescore_no_ngram.json`,
  `results/train_ibo_bbj_fix.json`, etc.
- Source the content from `PHASE1_TRAINING_RESULTS.md` and `CHANGELOG.md`, which already
  document every run's numbers in prose/tables — you're formalizing what's already reported,
  not re-deriving new numbers. `scripts/kaggle/train/first_run_partial_results.json` already
  exists as one example of the shape to follow; there's also
  `scripts/kaggle/rescore_no_ngram/output/rescore_no_ngram_results.json` (gitignored, local
  only) you can use as another real example if it's still present on this machine.
- Keep each JSON's schema close to what the actual training/rescoring scripts already write
  (see `scripts/kaggle/*/​*.py`'s `results_path.write_text(json.dumps(...))` calls for the
  exact shape each script produces) — don't invent a new schema from scratch.
- Add a short `results/README.md` explaining what's here and pointing to
  `PHASE1_TRAINING_RESULTS.md` for the narrative version.

### 2. A pinned `requirements-kaggle.txt`

- At the repo root, add `requirements-kaggle.txt` — the exact package versions this project's
  Kaggle kernels have actually been running against. Start from `pyproject.toml`'s
  `dependencies` and `kaggle` extra (the `>=` minimums already there), and pin each to the
  specific version already proven working — check `scripts/kaggle/push_code_dataset.py` and
  any kernel's printed pip output if you have access to old Kaggle run logs; otherwise pin to
  the `>=` minimum already declared, and say clearly in a comment that these are the declared
  minimums, not independently re-verified exact pins, if you can't verify the exact version
  actually used.

### 3. README pointer

- Add one line to `README.md`'s "More" section (near where `CHANGELOG.md`/`CONTRIBUTING.md`
  are already listed) pointing to the new `results/` directory.

## Done means

- `results/` exists with at least the runs already described in `PHASE1_TRAINING_RESULTS.md`.
- `requirements-kaggle.txt` exists and is referenced from `README.md`'s Kaggle section.
- Nothing in `src/` or existing scripts changes — this task is purely additive.
- `ruff check .` and `pytest` still pass (they shouldn't be affected, but confirm).
