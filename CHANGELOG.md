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
