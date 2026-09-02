# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- Project scaffolding: package layout, config template, CI/test/docs directories.
- Phase 0: eval harness (`afrinorm.eval.metrics` — CER, WER, DER, WDER, BLEU, ChrF), with
  DER/WDER implemented from scratch since no library provides them.
- Phase 0: `afrinorm.data.config` (language YAML loader/validator) and `afrinorm.data.afriadr`
  (loader for the real masakhane/AfriADR benchmark).
- Real per-language configs for all 5 AfriADR languages (bbj, fon, ibo, wol, yor), with
  diacritic inventories derived directly from the actual data, not assumed.
- `VALIDATION.md` — harness validated two ways: hand-computed unit tests (22 passing), and a
  real-data sanity pass (a "no-op" baseline against the actual AfriADR test sets, all 5
  languages) confirming DER=1.0 exactly and CER patterns matching known linguistics
  (Yorùbá highest, Wolof lowest).

### Fixed

- 8-angle code review of `staging..development` found and fixed real issues before promotion:
  - `_to_letter_units` silently discarded a combining mark with no preceding base character
    (plausible ByT5 failure mode) — now counted via an empty-base letter unit.
  - `compute_der`/`compute_wder` used `zip()`, silently truncating on a references/hypotheses
    length mismatch instead of raising like `compute_cer`/`compute_wer` (jiwer) already do.
  - `LanguageConfig.from_dict` didn't validate that `diacritic_inventory`/`eval_metrics` were
    lists — a YAML string scalar silently mangled into a nonsensical per-character tuple.
  - `scripts/inspect_afriadr.py` reimplemented `_to_letter_units`'s diacritic-scanning logic
    independently; replaced with a new public `diacritic_marks_in_use()` in `metrics.py` so
    there's one source of truth.
  - `evaluate_all` recomputed the same per-pair alignment 2-3x (DER, WDER, and the word-count
    denominator each redid it separately); merged into one shared pass.
  - `scripts/inspect_afriadr.py`'s main loop had no error handling — one language failing lost
    every already-computed language's results, since output was only written at the end. Now
    wrapped per-language with results written for whatever succeeded.
  - `VALIDATION.md` formatted 0-1 fractions and 0-100 scores identically with no scale label.
  - Added `skeleton_violation_rate` as a new diagnostic (flagged as a PLAUSIBLE finding, not
    fixed outright — the underlying over-penalization behavior is a documented, intentional
    tradeoff, but now at least visible per-batch rather than silent).
- Re-running the harness against real data after these fixes surfaced two genuine AfriADR
  data-quality findings (not code bugs): `target`/`text` column encoding inconsistencies for
  non-breaking space (bbj/fon/ibo, now normalized) and ellipsis character vs `"..."` (wol/yor,
  documented as a known small residual gap, not fixed — see `VALIDATION.md`).
