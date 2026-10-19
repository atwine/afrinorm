# Contributing to AfriNorm

Thanks for considering it. This document covers filing an issue, opening a PR, and what gets
checked before either gets reviewed.

## Filing an issue

Useful issues are specific. A few shapes that are especially welcome:

- **A new language.** Say which language, which script, and where the aligned corpus (text ↔
  correctly diacritized target) would come from. See [Add a language](README.md#add-a-language) in
  the README for what "adding a language" actually involves — a config file, a data loader and
  a run script, not new model code.
- **A metric or eval-harness bug.** Include the exact input that produces the wrong output. If
  you're not sure it's wrong, say what you expected and why.
- **A data-quality finding.** If you spot an encoding inconsistency or annotation error in
  AfriADR or another source corpus, report it with the specific example — this project has
  already found and documented a few real ones (see [`VALIDATION.md`](VALIDATION.md)), and
  more are worth knowing about.
- **A question about the design.** Genuinely fine — open an issue rather than guessing.
  [`docs/design.html`](docs/design.html) has the full reasoning behind most decisions; if it
  doesn't answer your question, that's useful signal the doc needs updating too.

## Opening a pull request

This repo follows a `main` ← `staging` ← `development` ← feature-branch model:

1. Branch off `development`, not `main` or `staging` directly.
2. Name the branch for what it does: `feature/...`, `fix/...`, `chore/...`.
3. Open the PR against `development`. `staging` and `main` are promotion targets, reached
   through review, not direct PR targets for new work.

### Before you open it

```bash
pytest              # full suite must pass
ruff check src tests scripts   # must be clean; ruff check --fix handles most issues itself
```

If your change touches `src/afrinorm/eval/metrics.py`, `src/afrinorm/data/config.py`, or
`src/afrinorm/models/byt5.py`, add tests — see `tests/test_metrics.py`, `tests/test_config.py`,
and `tests/test_byt5.py` for the existing patterns:

- Metric changes need **hand-computed expected values**, not just "it ran without crashing."
- Model-related tests use a tiny randomly-initialized model, not the real pretrained weights —
  keep it that way; the real weights get validated for real on Kaggle instead (see
  `scripts/kaggle/train_smoke/` and [`PHASE1_SMOKE_TEST.md`](PHASE1_SMOKE_TEST.md) for that
  pattern).

### What a good PR description includes

- What changed and why — not just what, the codebase already shows what.
- If you found a real bug while building this (not just fixed one you were told about), say so
  and how you confirmed it's real. This project's own history is full of exactly that pattern —
  see the `CHANGELOG.md` "Fixed" entries for the shape a good writeup takes.
- Test output or a validation result if the change is non-trivial. "It passed CI" is necessary,
  not sufficient, for anything touching the eval harness or training pipeline.

## Project norms worth knowing before you contribute

- **Validate against real data, not just unit tests, for anything that touches real language
  data.** This project has repeatedly found real bugs (and real data-quality issues) only
  visible once actual AfriADR data ran through the code — see `VALIDATION.md` and
  `PHASE1_SMOKE_TEST.md` for examples. A change that only passes synthetic unit tests hasn't
  been fully checked.
- **Don't overclaim.** If a result is mixed, say so — see how `PHASE1_SMOKE_TEST.md` reports a
  model that isn't good yet, plainly, rather than only reporting the parts that look good.
- **Cite what you're building on.** This project extends `masakhane/AfriADR` and
  `MAFAND-MT` — see the [Attribution](README.md#attribution) section in the README. New data
  sources need the same treatment.

## Code style

`ruff` is the source of truth — run `ruff check --fix` before committing rather than
hand-matching style. Beyond that: prefer clear code over comments explaining what it does;
reserve comments for *why* something non-obvious was done a certain way (several examples of
this throughout `src/afrinorm/` — e.g. the `skeleton_violation_rate` docstring in
`metrics.py` explaining a known limitation, not just what the field is).
