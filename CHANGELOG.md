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

### Changed (2026-12-08)
- `CITATION.cff` now cites the paper under review: its title and its seven authors in order,
  names as the paper writes them. The old file listed six authors and did not pass the CFF
  schema check; the new one does (`cffconvert --validate`).
- `scripts/train_byt5.py` now picks the saved checkpoint by validation CER, as the published
  results did, instead of by validation loss. `--select-by loss` restores the old behaviour;
  `--select-by der` is also available.
- README shortened to what a new user needs: install, train, restore, score, add a language.
  The detailed add-a-language guide moved to `docs/ADD_A_LANGUAGE.md`; extra install options
  and the paper-rebuild commands moved to `docs/DEVELOPMENT.md`.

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

### Added (Kaggle GPU infrastructure)

- `scripts/kaggle/push_code_dataset.py` — packages `src/`/`configs/`/`pyproject.toml` as a
  private Kaggle Dataset, so a Kaggle kernel gets our code without a GitHub credential ever
  touching Kaggle's side.
- `scripts/kaggle/run_kernel.py` — generic push/poll/pull for any Kaggle kernel (reusable for
  the real Phase 1 training job, not just the smoke test).
- `scripts/kaggle/smoke_test/` — end-to-end infrastructure proof: dataset attaches, package
  installs, a **real CUDA op actually runs** (not just `torch.cuda.is_available()`), the eval
  harness and real language configs work. Verified live on a Tesla T4.
- New `kaggle` optional dependency group in `pyproject.toml`.

### Fixed (found while building the above)

- `push_code_dataset.py`'s dataset-existence check used `kaggle datasets list -m`, which
  paginates (20/page) with no ordering guarantee — silently missed an existing dataset and
  tried `create` again instead of `version`. Fixed to query the specific dataset ref directly
  via `kaggle datasets metadata`, a real existence check (exit 0 vs. non-zero).
- `torch.cuda.is_available()` returning `True` is not proof a GPU actually works: Kaggle
  assigned a Tesla P100 by default, whose compute capability (sm_60) the pre-installed
  PyTorch build no longer supports — every real op would have failed silently past the
  naive check. The smoke test now runs an actual CUDA matmul, and `kernel-metadata.json`
  pins `"machine_shape": "NvidiaTeslaT4"` rather than leaving the GPU type to chance.
- Kaggle's own `kernels output` command hit the same Windows cp1252 console-encoding crash
  as `scripts/inspect_afriadr.py` when pulling logs containing diacritics — `PYTHONIOENCODING`
  alone didn't fix it for file writes; `PYTHONUTF8=1` does. Documented in the README.

### Added (Phase 1: ByT5 training)

- `src/afrinorm/models/byt5.py` — ByT5 fine-tuning: `load_model_and_tokenizer`,
  `build_dataset`, `TrainConfig`, `train_byt5` (HuggingFace `Seq2SeqTrainer`), and
  `generate_predictions` for inference.
- `scripts/train_byt5.py` — CLI entry point tying together AfriADR loading, training, and
  scoring with the real Phase 0 eval harness (not just training loss).
- 6 new unit tests (`tests/test_byt5.py`) covering tokenization/dataset-building with the
  real (lightweight, vocabulary-free) ByT5 tokenizer, and the full `Seq2SeqTrainer` wiring
  with a tiny randomly-initialized model — deliberately avoids downloading the real 300M-param
  pretrained weights in the standard test suite; that's validated for real on Kaggle instead
  (see `PHASE1_SMOKE_TEST.md`).
- `scripts/kaggle/train_smoke/` — a small but real training run on live Tesla T4 hardware,
  proving the pipeline works with actual pretrained weights before spending GPU budget on the
  full Phase 1 run. Full writeup, including two real bugs found and fixed along the way
  (a misleading single-metric success check, and a missing generation repetition guard):
  `PHASE1_SMOKE_TEST.md`.
- `scripts/kaggle/run_kernel.py` gained `--output-file-pattern`, so a training kernel's
  checkpoint can stay on Kaggle (browsable from the kernel's own page) while only small
  text/log/json artifacts get pulled locally — a ~1.2GB checkpoint pull once broke mid-download
  and wasted real time before this fix.

### Added (Phase 1: real full-dataset training)

- `scripts/kaggle/train/` — the real training run: full AfriADR train/val/test splits, all
  5 languages, 5 epochs each. `PHASE1_TRAINING_RESULTS.md` has the full writeup.
- Real results: Wolof DER 1.00 → 0.34 (66% relative reduction, one test example an exact
  character match) — the strongest result across all 5 languages. Igbo, Yorùbá, Fon, and
  Ghomálá' show smaller but real improvements, with Yorùbá and the two smallest languages
  hitting a truncation/complexity issue Wolof and Igbo don't.
- Corrected an earlier hypothesis: "more training data → better results" (drawn from the
  first 3 languages) doesn't hold once Yorùbá and Wolof are in — Yorùbá has nearly as much
  data as Igbo but performs like the smallest languages. Diacritic density (Yorùbá has the
  highest no-op CER of all 5, per Phase 0) is a more likely factor, flagged as an open
  question rather than assumed.
- **The recurring random-capitalization artifact was investigated and measured, not just
  flagged.** A pure case difference alone does register as a "skeleton violation" in the eval
  harness (NFD decomposition treats uppercase/lowercase as different base characters), and
  `skeleton_violation_rate` jumped to 87-97% for every language post-training — but measuring
  the actual real predictions (reusing the production alignment code, classifying each
  divergence as case-only vs. genuine) across the FULL test sets (1,500 `wol` / 1,558 `yor`,
  via `scripts/kaggle/rescore/`, a training-free rerun of the saved checkpoints) confirmed:
  case-only differences account for 13.6% of `wol`'s counted diacritic errors and 4.2% of
  `yor`'s — ignoring case entirely would only move DER by 8.4% (`wol`) and 3.4% (`yor`)
  relative. Real, but a small effect, not the "top priority" it was first flagged as.
- **The real driver of `yor`'s poor numbers, found in the same pass: 52.4% of `yor`'s test
  predictions are truncated to under 60% of the reference length** (vs. 4.6% for `wol`).
  Consistent with `max_length=256` bytes in `src/afrinorm/models/byt5.py` being too tight for
  `yor`'s heavier per-character diacritic byte-density.
- **Fixed and verified.** Measured the real tokenized length of every language's target
  sentences before picking a new value: `yor` had 24.2% of targets over 256 tokens (p95=393,
  p99=533), `fon` 18.1% (p99=557). Raised `DEFAULT_MAX_LENGTH` 256 → 512 and retrained `yor`
  only (`scripts/kaggle/train_yor_fix/`, batch size reduced 8 → 4 to offset the longer
  sequences and avoid repeating the earlier OOM). Truncation dropped from 52.4% to 3.3%
  (816/1,558 → 51/1,558); DER improved 0.684 → 0.526 (23% relative) and CER 0.592 → 0.331
  (44% relative, the first time `yor`'s fine-tuned CER beat its own no-op baseline). `yor`
  still trails `wol`'s 0.336 DER post-fix — a genuine remaining gap, not an artifact.
  `fon` showed a similar affected-token rate but hasn't been retrained/verified yet.

### Fixed (found while building the above)

- Disk-space bug: every language's checkpoint (a Trainer intermediate save + a separate
  "final" export, redundant with each other) was kept simultaneously across all 5 languages
  with nothing cleaned up — by language 4, Kaggle's working-directory disk quota was
  exhausted. `wol` failed with a corrupted checkpoint write, `yor` failed outright with
  "No space left on device". Fixed: each language's redundant intermediate checkpoint is
  removed right after training finishes, keeping only the one worth retaining.
- A batch-size increase (8 → 16), reasoned to be safe because `fp16` roughly halves
  activation memory, caused an immediate CUDA OOM on both `wol` and `yor` instead — fp16's
  savings weren't enough headroom for byte-level sequences up to 256 long. Reverted to 8,
  the value proven across every successful run. `fp16` itself stayed on as a valid,
  independent speed lever — the batch size was the part that needed walking back.
- User asked directly why Kaggle's advertised "2x T4" option wasn't being used for more
  speed. Checked the actual kernel-push API source rather than guessing: only three
  `machine_shape` values are supported at all (`NvidiaTeslaT4`, `NvidiaTeslaP100`,
  `Tpu1VmV38`) — no dual-GPU option is exposed through the API this pipeline uses; that
  setting is UI-only.
- User also asked whether live training progress could be monitored rather than only
  QUEUED/RUNNING/COMPLETE/ERROR polling. Found and verified `kaggle kernels logs -f`
  (streams real running console output, unlike `kernels output` which returns nothing
  until a run completes) — confirmed working live against the actual in-progress run.

### Added (project audit)
- `docs/PROPOSED_UPDATES.md` / `docs/proposed-updates.html` — an independent audit of the
  idea, plan, literature grounding, and every result to date, scored 51/100 for
  publishability. Two verified critical findings: `no_repeat_ngram_size=3` applied at the
  *byte* level forbids the decoder from producing the correct output for 89-98% of real test
  references (plausible root cause of the case artifact, the worse-than-no-op CER, and
  truncation); `compute_der` is recall-only and scores a hypothesis that adds diacritics
  everywhere as 0.0 error. Full findings folded into `docs/design.html`'s phased plan under
  the phase each belongs to, plus a new Phase 1.5 to fix the result layer before Phase 2.

### Fixed (yor max_length fix, verified)
- `DEFAULT_MAX_LENGTH` raised 256 → 512 (`src/afrinorm/models/byt5.py`) after measuring the
  real tokenized length of every language's targets: `yor` had 24.2% of targets over the old
  cap (p99=533). Retrained `yor` only and confirmed by measurement, not assumption: truncated
  outputs dropped from 52.4% to 3.3%, DER improved 0.684 → 0.526, CER improved 0.592 → 0.331
  (the first time on this project a fine-tuned CER beat its own no-op baseline).

### Attempted (fon max_length fix — did not resolve truncation)
- `fon` showed a similar affected-token rate (18.1%, p99=557) in the same measurement, so it
  was retrained the same way. **Unlike `yor`, the fix barely moved the numbers**: DER
  0.77 → 0.744, CER 0.606 → 0.564 (still far worse than the 0.173 no-op baseline), and
  truncated outputs remained at 50.1% (791/1,579) — the sample predictions show generation
  stopping mid-sentence, not running out of allowed length. A real negative result, not a
  dead end: it points away from `max_length` as `fon`'s bottleneck and toward the audit's
  C1 finding (the byte-level `no_repeat_ngram_size` constraint) as the more likely shared
  root cause of truncation across languages — now the more urgent next fix.

### Fixed (the real fix — C1 confirmed, default changed)
- **`generate_predictions`'s default `no_repeat_ngram_size` changed 3 → 0 (disabled)** in
  `src/afrinorm/models/byt5.py`, after directly confirming the audit's C1 finding rather than
  just suspecting it. `scripts/kaggle/rescore_no_ngram/` reloaded the current checkpoints for
  `wol`, `yor`, and `fon` (inference only, no retraining) and regenerated with the constraint
  removed. Every metric moved sharply for every language: DER improved 55-82% relative
  (`wol` 0.336→0.150, `yor` 0.526→0.096, `fon` 0.744→0.327), CER improved 58-84% relative, and
  truncation was essentially eliminated (`fon` 50.1%→0.4%, `yor` 3.3%→0.0%, `wol` 4.6%→1.8%).
  `skeleton_violation_rate` — the subject of an earlier, now-superseded investigation into a
  "case artifact" — collapsed from 90-97% to under 10% for all three. The byte-level repetition
  guard, not the model's actual diacritic-restoration ability, was capping every Phase 1 result
  reported so far.
- `ibo` and `bbj` could not be included in this confirmation: their checkpoints no longer exist
  (overwritten by the `wol`/`yor` recovery run before either could be rescored). Retraining
  both from scratch with the corrected default is now the top-priority remaining item — see
  `PHASE1_TRAINING_RESULTS.md`.

### Added (data quality QA pass)
- `scripts/inspect_data_quality.py` / `DATA_QA.md` — length/duplication/encoding QA pass
  across all 5 AfriADR languages (audit finding m3), run while the `ibo`/`bbj` retrain was in
  progress. Two new findings beyond what the audit already knew: `wol` has a **second**
  outlier beyond the one the audit found, this one in the *test* split (1,310 tokens vs. a
  p99 of 432); `ibo` has **163 cross-split duplicate (text, target) pairs** — the same
  sentence appearing in more than one of train/validation/test, a real leakage risk in
  AfriADR's own published splits, not this project's loading code. `yor` has 1 such pair;
  `bbj`/`fon` are clean on both counts. Reports only — no filtering behavior changed, since
  excluding rows from a published benchmark's splits is a reproducibility decision that needs
  a human call, not a script's.

### Added (diacritic precision/recall/F1 — closes the DER blind spot)
- `compute_diacritic_precision`, `compute_diacritic_recall`, `compute_diacritic_f1` added to
  `src/afrinorm/eval/metrics.py` (audit finding C3: `compute_der` only counts errors at
  reference diacritic-bearing positions, so a hypothesis that adds spurious diacritics is
  invisible to it — `compute_der(["abc"], ["ábć"])` returns `0.0`). Recall is defined as
  exactly `1 - DER` by construction (same false-negative count, same denominator), not
  recomputed independently, so the two can never silently drift apart. Precision counts both
  pure over-diacritization (reference has none, hypothesis adds one) and wrong-mark
  substitutions (reference has one diacritic, hypothesis emits a different one) as false
  positives. `evaluate_all` now returns 10 metrics, not 7.
- Internals refactored to support this without duplicating the alignment pass:
  `_diacritic_errors_for_pair` → `_diacritic_stats_for_pair`, now returning a `_PairStats`
  dataclass (tp/fp/fn/bearing/...) instead of a growing positional tuple;
  `_corpus_diacritic_stats` now returns a dict instead of a fixed 3-tuple.
- 5 new tests in `tests/test_metrics.py`, including a regression test asserting
  `diacritic_recall == 1 - der` holds across a mix of correct/missing/wrong/spurious
  diacritics, and a test reproducing the audit's exact blind-spot example.
  `VALIDATION.md` regenerated: the no-op baseline now visibly shows
  `diacritic_precision=1.0` / `diacritic_recall=0.0` for every language — a live
  demonstration of the documented caveat that precision alone can be trivially perfect for a
  hypothesis that predicts nothing, and must be read alongside recall.

### Added (Unicode normalization at the data layer — a real, large finding)
- `afrinorm.data.afriadr.normalize_unicode` (NFC) added and applied to both `text` and
  `target` in `load_split` (audit finding M4: normalization was a stated hard constraint in
  the design doc, Section 4.2, but was never implemented in the data-loading path — only the
  metrics module normalized, internally, for scoring). Measured against real AfriADR data
  before assuming impact, not guessed: **`bbj` had 89.5% of rows (4,294/4,795) stored in
  decomposed (NFD) Unicode form**, all changed by this fix; `fon` 6.9% (376/5,443);
  `ibo`/`wol`/`yor` 0% (already fully NFC). `bbj` has been the weakest or joint-weakest
  language in every Phase 1 result so far — a byte-level model training on inconsistent byte
  sequences for 90% of one language's training data is a real, plausible contributor.
  3 new tests in `tests/test_afriadr.py` (43 total, all passing).
- **Timing gap, flagged explicitly**: this fix was pushed to the Kaggle code dataset *after*
  the `ibo`/`bbj` retrain (the C1 fix, launched earlier the same session) was already running
  — that in-flight run does not include this normalization. Its `bbj` numbers should not be
  read as final; a follow-up `bbj`-only retrain with normalization included is now warranted.

### Fixed (ibo/bbj retrained with the corrected default — ibo now the best language)
- `scripts/kaggle/train_ibo_bbj_fix/` completed: both languages retrained from scratch
  (`max_length=512`, `no_repeat_ngram_size=0`), since their pre-fix checkpoints no longer
  existed and couldn't be rescored the way `wol`/`yor`/`fon` were.
- **`ibo`: DER 0.74 → 0.060** (92% relative reduction), CER 0.439 → 0.015 (beats its own no-op
  baseline of 0.098 for the first time), 0% truncation, `skeleton_violation_rate` 0.13%.
  **`ibo` is now the single best-performing language in the project** — better than `yor`
  (0.096) and `wol` (0.150), a complete reversal from every earlier ranking, where `ibo` was
  solidly mid-tier.
- **`bbj`: DER 0.77 → 0.391** (49% relative reduction) — substantial, even though this run
  predates the Unicode normalization fix above. `bbj` is now the clear worst performer of the
  five (worse than `fon`), and is the one remaining language whose number isn't final: a
  follow-up `bbj`-only retrain with normalization included is still needed.
- Corrected ranking, best to worst DER: `ibo` (0.060) < `yor` (0.096) < `wol` (0.150) <
  `fon` (0.327) < `bbj` (0.391, provisional). Full writeup: `PHASE1_TRAINING_RESULTS.md`.

### Fixed (bbj retrained with Unicode normalization — hypothesis tested, not confirmed)
- `scripts/kaggle/train_bbj_fix2/` completed: `bbj` retrained a second time with NFC
  normalization included, isolating its effect from the C1 fix already applied
  (`train_ibo_bbj_fix`'s DER 0.391, CER 0.117, no normalization).
- **DER 0.391 → 0.386, CER 0.117 → 0.115 — a half-point move, not the large jump the
  89.5%-affected-rows finding suggested it might.** The hypothesis that Unicode encoding was
  holding `bbj` back didn't hold up when actually tested. `bbj` remains the clear
  worst-performing language of the five; its real bottleneck is most likely its training set
  being the smallest of all five (2,232 examples) combined with genuine diacritic/tonal
  complexity for Ghomálá', not primarily a data-encoding artifact. The normalization fix
  itself stays in place (more robust regardless of effect size here) — this result just means
  it isn't the explanation for `bbj`'s gap.
- First real-model demonstration of the new diacritic precision/recall/F1 metrics on an actual
  training run: `bbj`'s corrected result is precision 0.622 / recall 0.614 / F1 0.618.
- **All 5 languages are now on fully corrected numbers.** Final ranking, best to worst DER:
  `ibo` (0.060) < `yor` (0.096) < `wol` (0.150) < `fon` (0.327) < `bbj` (0.386). The
  retraining/rescoring phase of the C1 investigation is complete.

### Fixed (code review of the branch's accumulated work — 10 findings, all fixed)
- Most severe: `scripts/kaggle/rescore_no_ngram/`'s checkpoint selection picked whichever
  attached kernel source mounted `<lang>/final` first, with no ordering guarantee — could
  have silently scored a stale checkpoint under the wrong `max_length`. Now selects
  deterministically by the expected source kernel slug, with a loud fallback warning.
- CER/WER now NFC-normalize before scoring (`jiwer` does no Unicode normalization of its
  own, unlike DER/WDER's internal NFD handling) — fixed both at the generation source
  (`byt5.generate_predictions`) and the metrics layer, for defense in depth.
- WDER no longer undercounts a spurious diacritic added to a word that already carries one
  elsewhere (a real correctness gap in the denominator/numerator accounting).
- Centralized checkpoint-cleanup and truncation-rate logic — previously copy-pasted across
  5-6 Kaggle scripts — into `afrinorm.models.byt5.cleanup_intermediate_checkpoints` and
  `afrinorm.eval.metrics.compute_truncation_rate`; pinned `no_repeat_ngram_size` explicitly
  in scripts whose before/after comparisons depended on the (now-changed) library default;
  batched tokenization in `scripts/inspect_data_quality.py`; documented the
  skeleton-violation over-penalization caveat on the diacritic precision/F1 docstrings.
- 54 tests pass (8 new), `ruff` clean across the repo.
- **Re-ran `rescore_no_ngram` after the checkpoint-selection fix** to check whether the bug
  had actually affected the `wol`/`yor`/`fon` numbers already reported above. It hadn't:
  the rerun returned DER 0.1497/0.0960/0.3270, matching the already-reported
  0.150/0.096/0.327 exactly. The final ranking above stands unchanged; the fix only
  guarantees correctness on any future rerun with multiple attached checkpoint sources.

### Added (repo discoverability, ahead of promoting this branch)
- README badges (Python version, PyTorch, Transformers, ByT5, Apache-2.0 license, ruff) and
  GitHub repo topics (`python`, `pytorch`, `nlp`, `huggingface`, `byt5`, `machine-learning`,
  `diacritics`, `low-resource-languages`, `african-languages`, `seq2seq`) for discoverability.

### Added (diacritic-complexity profiling — `docs/design.html` Section 4.3, "Contribution 3")
- `afrinorm.eval.complexity`: implements Cohen & Pinter's (2026, CAWL, best student paper)
  four corpus-level information-theoretic diacritic-complexity metrics (Rune Surprisal,
  Diacritic Token Surprisal, Diacritic Structural Surprisal, Diacritic Density), reusing the
  project's existing NFD letter-unit decomposition. 10 new tests, all hand-computed.
- `scripts/complexity_profile.py` runs it across all 5 AfriADR languages and checks each
  metric's correlation with final DER — writes `COMPLEXITY_PROFILE.md`.
- **This was meant to run *before* training as a pre-registered prediction; it didn't, on this
  project's actual timeline (a more urgent decoding bug came first) — this is a retrospective
  check, documented as such, not a blind prediction dressed up as one.**
- **Real findings, not just a settled score table**: Diacritic Structural Surprisal (DSS) — a
  frequency-independent measure of how many different diacritic forms a base letter can take
  — correlates most with final DER of the 4 metrics tested (Spearman r=+0.60), matching Cohen &
  Pinter's own finding that DSS is the strongest predictor for multi-diacritic scripts. `bbj`
  has both the most distinct diacritic-marked letter forms of any language (194) and the
  smallest corpus, giving "more forms, less data" as a concrete, evidence-backed hypothesis for
  its weak performance instead of "smallest dataset" alone. `ibo` has by far the lowest
  Diacritic Token Surprisal (0.007 bits, near-perfectly predictable which mark occurs where),
  a plausible mechanistic contributor to it being the strongest language, alongside its large
  training set. With only 5 languages, none of this is statistically decisive on its own — see
  `COMPLEXITY_PROFILE.md` for the full caveat and per-language breakdown.

### Added (Phase 1.5 audit findings, via a local multi-agent workflow — see `handoff/`)

Devin and Codex write and test each task in an isolated git worktree; Claude reviews and
merges into `development` locally (no GitHub round-trip needed for that part).

- **Skeleton-preserving projection at inference** (T4) —
  `afrinorm.models.byt5.project_to_skeleton`, guarantees model output shares the input's
  base-letter skeleton by construction (aligns output to input on base letters via the same
  `SequenceMatcher` technique the eval harness uses, falls back to the input's own undiacritized
  letter wherever the model changed/added/dropped a base character). Wired into
  `generate_predictions` behind `enforce_skeleton: bool = True` — a corrected library default,
  same precedent as `no_repeat_ngram_size`'s default change: any caller reproducing a
  historically published number must pin `enforce_skeleton=False` explicitly.
- **`afrinorm restore` CLI implemented** (T5) — was a stub; now validates `--lang` against the
  real language list, warns to stderr when `--checkpoint` is omitted, and prints restored text.
- **Reproducibility artifacts** (T3) — a committed `results/` directory (one JSON per completed
  Kaggle run, so headline numbers are reproducible from the repo, not only from Kaggle's own
  rotating kernel pages) and a pinned `requirements-kaggle.txt`.
- **Automatic-metric-strictness caveat** (T6) — `PHASE1_TRAINING_RESULTS.md` now states plainly
  that AfriADR's inputs are synthetic (diacritics mechanically stripped from clean text, not a
  real user's partially-marked, code-switched, typo-laden text), citing Náplava et al. (2021)'s
  finding that ~44% of their model's "errors" on real Czech text weren't errors at all.
- **Validation-split re-check** (T7, first Tier 3 task run end-to-end on real Kaggle GPU) — every
  truncation/case-artifact diagnostic this project ran was originally scored on the **test**
  split; re-running on **validation** confirms the same final language ranking holds, with real
  per-language movement. Genuine finding: the case-artifact check now reports zero classifiable
  positions on all 5 languages — superseded by skeleton-preserving projection (T4), not a bug.
- **BiLSTM-CRF comparison baseline** (T8a, part of
  [issue #5](https://github.com/atwine/afrinorm/issues/5)) —
  `src/afrinorm/baselines/bilstm_crf.py`, a character-tagging BiLSTM + CRF baseline for `ibo`
  and `yor`, trained locally on CPU (no Kaggle GPU needed — small enough to be practical on a
  laptop). New optional `baselines` dependency group (`pytorch-crf`). Genuine, unexpected
  finding: this simple baseline **nearly ties** the fine-tuned ByT5 model on `ibo`
  (DER 0.0649 vs 0.060) — not the clear win over a simple baseline that was assumed going in.
  Real but more moderate gap on `yor` (0.1429 vs 0.096). See `results/bilstm_crf_baseline.json`.
- A real process bug found and fixed along the way: running a worktree's own `pytest` via the
  main repo's editable-installed `.venv` silently tested the **main repo's** `src/`, not the
  worktree's — confirmed the hard way via an `ImportError` that shouldn't have occurred. Fixed
  by prepending `PYTHONPATH=src` for any worktree task touching `src/`; documented in
  `handoff/AGENT_PROTOCOL.md`.
- **Zero-shot LLM baseline** (T8b, part of [issue #5](https://github.com/atwine/afrinorm/issues/5))
  — `scripts/zeroshot_llm/zeroshot_llm.py`, a new `--base-url` flag lets it call any
  OpenAI-compatible endpoint, not just OpenRouter (used to run for free against a self-hosted
  Llama 3.3 server). Requires `OPENROUTER_API_KEY` for a real OpenRouter run; `--dry-run` needs
  no key. Per-sentence checkpointing so an interrupted run never loses already-generated output
  or re-pays for it on resume. Real result, all 5 languages: Llama 3.3 loses decisively to the
  fine-tuned ByT5 model on every language (DER 0.39–0.89 vs. ByT5's 0.06–0.39). See
  `results/zeroshot_llm/*.json`.
- **Reproduce a published number** (T8c, part of
  [issue #5](https://github.com/atwine/afrinorm/issues/5)) —
  `scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py` + `src/afrinorm/data/yad.py`
  (new YAD dataset loader). Inference-only calibration check against the pre-existing
  `Davlan/mT5_base_yoruba_adr` checkpoint (no training needed) confirms 4/6 metrics (WER, WDER,
  BLEU, ChrF) land within ±10% of Ayoola & Olukanmi (2026)'s published numbers; CER/DER diverge,
  matching a pre-registered risk flag that DER has no standardized formula across the
  literature. New required dependencies: `numpy`, `sentencepiece`. See
  `results/reproduce_ayoola_yad.json`.
- **3-seed reruns + real-metric checkpoint selection, complete** (T9) —
  `TrainConfig.metric_for_best_model` (new, defaults to `"loss"`, unchanged for every existing
  caller) + `afrinorm.models.byt5.build_compute_metrics` wire real CER-based checkpoint
  selection into `Seq2SeqTrainer`, replacing validation-loss selection. `aggregate_seed_results`
  computes mean/sample-stdev across seeds. Started on Kaggle (`scripts/kaggle/train_3seed/`),
  finished on a directly-accessible GPU server (2x A100) after Kaggle's weekly GPU quota
  repeatedly blocked it — new `scripts/train_3seed_server.py`. **Final DER, mean ± std, all 5
  languages, best to worst: `ibo` 0.0596 ± 0.0015, `wol` 0.0852 ± 0.0029, `yor` 0.0938 ± 0.0010,
  `fon` 0.330 ± 0.004, `bbj` 0.389 ± 0.003.** `wol`/`yor` swapped positions vs. the earlier
  single-seed ranking. `bbj` closely reproduces its original Kaggle number (0.390), confirming
  it was real, not a fluke; `fon` is a first-ever clean 3-seed result (two prior Kaggle attempts
  both hit CUDA OOM). Getting a trustworthy result at this scale surfaced 4 real bugs, none
  visible at smoke-test scale: `Seq2SeqTrainingArguments` never set `generation_max_length`, so
  CER-based checkpoint selection was silently choosing checkpoints based on ~21-byte-truncated
  generations (`fon` scored DER 1.0 under this bug before the fix); `fp16` upgraded to `bf16` on
  GPUs that support it (real NaN losses on this project's new hardware); a
  `transformers==5.0.0` tokenizer decode path rebuilt its full added-tokens dict on every call,
  making real eval passes take 20+ minutes; and `compute_metrics` sanitized Trainer's `-100`
  cross-batch padding sentinel for labels but never for predictions, a 100%-reproducible crash
  on `fon`'s real eval set. Two more bugs were specific to the new server environment (a
  `torch==2.14` Triton-JIT crash, a `transformers==5.17` checkpoint-reload weight-loss bug),
  both fixed by pinning to Kaggle's actual, already-validated versions
  (`scripts/server_requirements_pin.txt`) rather than floating to whatever's newest on PyPI. See
  `results/README.md` for the full detail.
- **Phase 2 groundwork: Ewe, Bambara, Twi data pipeline** (T10, no training yet) —
  `src/afrinorm/data/mafand_mt.py` loads and diacritic-strips real MAFAND-MT translation data
  for 3 new languages, plus their language configs (`diacritic_inventory` independently
  verified against the real data for each). This project's first diacritic-*stripping*
  function — AfriADR always came pre-stripped by Masakhane, so nothing before this needed to
  build the clean-text → undiacritized direction.
- **First Phase 2 training run** (T10 follow-up) — `scripts/kaggle/train_ext/`, same pipeline
  and hyperparameters as Phase 1's `train_all.py`, zero code changes beyond the data source.
  The pipeline-generalization claim held; the data-source assumption didn't for 2 of 3
  languages. Real MAFAND-MT text for `bam`/`twi` is 86%/99.9% already-undiacritized (that's how
  these languages are actually typed informally), leaving almost no diacritic-restoration
  signal to train on — not a bug, a genuine limit of that specific corpus. `ewe` (only 37%
  already-undiacritized) shows real, if modest, improvement (DER 1.0 → 0.87, diacritic F1
  0.0 → 0.21). One operational hiccup along the way: `twi`/`bam` hit `CUDA OutOfMemoryError` at
  batch size 8 (no single deterministic cause confirmed — reads as GPU memory variance, since a
  Phase 1 language trained fine with an even longer sequence outlier); reducing to batch size 4
  fixed it on retry. See `results/train_ext.json` and `PHASE1_TRAINING_RESULTS.md`'s "Phase 2"
  section for the full write-up.
- **Ewe training improvement, complete** (T14) — `ewe`-only re-run with CER-based checkpoint
  selection (T9's mechanism) and 10 epochs (up from 5, justified quantitatively in
  `scripts/kaggle/train_ext/train_ext.py`'s docstring). The script sat merged but unrun for
  weeks, queuing behind T9 on Kaggle the whole time; ran on the GPU server (new
  `scripts/train_ext_server.py`) the moment T9 cleared. **Real, substantial improvement: DER
  1.0 → 0.634** (37% relative reduction), `cer_improved=True`. Sample predictions confirm
  genuine diacritic learning (e.g. `atɔ` → `atɔ̃` correctly restored), not just a metric
  artifact. See `results/train_ext_t14.json`.
- Code review (medium effort, 8 finder angles) on the server scripts/bug fixes above found and
  fixed 6 real issues before promotion: a fully-trained checkpoint was deleted even when only
  the *scoring* step (not training) failed afterward, losing real GPU work with no recovery
  path (both new server scripts, now via a shared `scripts/_server_run_harness.py`); the new
  `tokenizer.all_special_ids` caching patched the shared tokenizer *class* rather than the
  specific instance (6 of 8 independent review angles flagged this same mechanism); the
  `generation_max_length` fix above was scoped too broadly, silently affecting every
  `train_byt5` caller instead of just the ones that opt into CER/DER checkpoint selection;
  resuming from a malformed `--output` JSON crashed the whole run instead of skipping the bad
  entry; and the predictions-side `-100` fix had no test coverage, unlike the pre-existing
  label-side test.

### Added (paper draft)

- `PAPER_OUTLINE.md` — section-by-section outline mapping every planned claim to the committed
  result file or doc that backs it, with a drafting order (results-first, abstract last).
- `PAPER_DRAFT.md` — full first draft, all nine sections plus abstract, keywords, and BibTeX
  references. Every table transcribed from `results/*.json`; every citation checked against a
  real search result before inclusion, with the one that could not be verified (Malema et al.
  2022, Northern Sotho) flagged in place rather than guessed at. Title fixed as "AfriNorm: A
  Reusable, Config-Driven Toolkit for Diacritic Restoration in African Languages".
- `COMPLEXITY_PROFILE.md` regenerated against T9's final multi-seed DER instead of the original
  single-seed numbers: every correlation strengthened (DSS +0.60 → +0.80, DTS +0.40 → +0.70,
  RS/density +0.10 → +0.50). The complexity metrics themselves are unchanged.

### Changed (journal-reviewer audit of the paper — target moved from workshop to journal)

- An independent reviewer-style read of `PAPER_DRAFT.md` against a journal bar (scored 68/100;
  every table re-verified against the JSON, the harness/model/complexity code read alongside the
  claims it supports, 168/168 tests passing). Findings and a step-by-step plan are in
  `handoff/PAPER_REVISION_PLAN.md`; the writing-only fixes were applied the same day:
  - **A real error in §5.4**: "37% relative improvement over the first pass" was 27%; 37% is
    against the no-op baseline. Both numbers now stated with the correct reference point, and
    the 8.7-epoch justification is shown as a formula rather than asserted.
  - **§5.3 calibration argument did not hold as written**: the CER divergence from Ayoola &
    Olukanmi (3x) was attributed to "DER has no standard definition", which only explains DER.
    Retitled "Partial calibration check"; reports the external checkpoint's 0.451 skeleton
    violation rate (was in the JSON, never in the paper); states the NFC-vs-NFD
    character-counting hypothesis for the CER gap as *testable and not yet tested*.
  - **The harness's documented cascade limitation** (`metrics.py` module docstring) and the
    `skeleton_violation_rate` diagnostic were disclosed in code but not in the paper. Now a
    paragraph in §4.3; Table 2 gained an SVR column; the non-zero `wol`/`yor` values are
    explained (the U+2026-vs-`...` reference artifact from `VALIDATION.md`).
  - **§6 prose defined Rune Surprisal incorrectly** ("entropy of the base letter distribution
    alone"); the code computes H(rune | base). Corrected to match `complexity.py`. Also added:
    the retrospective caveat moved to the top of the section; the aggregation-is-our-own-
    interpretation caveat from the module docstring; exact two-sided permutation p-values
    (DSS 0.13, DTS 0.23, RS/density 0.45 — none significant at n=5, stated plainly).
  - **Zero-shot LLM baseline fully specified**: `Meta-Llama-3.3-70B-Instruct-AWQ-INT4` (4-bit),
    server-default decoding, one zero-shot prompt, no in-context examples. Table 3 gained LLM
    skeleton-violation-rate and precision columns (Yorùbá stands out at 0.61 precision vs.
    0.07-0.21 elsewhere). "Directly answering an unsettled question" softened; "zero API cost"
    removed; BiLSTM-CRF flagged as single-run against a 3-seed main result.
  - Overclaims trimmed: dropped "normalizes orthographic variation" (nothing evaluates it) and
    "directly comparable to prior published numbers" (contradicted by §5.3); "every language" →
    "every African language"; "nine metrics" → nine reported, eight independent.
- `handoff/PAPER_REVISION_PLAN.md` — the remaining work as ~20 prioritised, self-contained
  items (P0 blockers → P3 GPU work), each with reviewer rationale, exact files, and a verify
  step. Tracked as T15 in `handoff/TASKS.md`.

### Changed (README restructured for end users; maintainer notes moved out)

- `README.md` rewritten around what a new user needs, in order: what it is → results → install
  → train / restore / score → add a language → roadmap → docs → attribution. Centered header
  with a new logo (`docs/assets/logo.svg`). Fixed four stale claims: the `afrinorm restore` CLI
  was described as "not yet implemented" (it has been since T5); training was described as
  running on Kaggle (it runs on the GPU server); the roadmap named the AfricaNLP workshop (now a
  journal); `evaluate_all`'s output listing omitted precision/recall/F1. Now states up front
  that there is no published checkpoint yet and a user must train before `restore` produces
  useful output. Install instructions made cross-platform.
- `docs/DEVELOPMENT.md` (new) — everything maintainer-facing that used to live in the README:
  repository layout, how to run tests with the right interpreter, where training runs (server
  now, Kaggle historically, with every operational lesson preserved), the Kaggle bootstrap-block
  duplication rationale, baselines, branching, and a one-paragraph project history.
- `CONTRIBUTING.md` and `.github/ISSUE_TEMPLATE/new_language.md` anchors updated
  (`#plugging-in` → `#add-a-language`).

### Added (security scanners, 2026-10-15)

- gitleaks pre-commit hook (`.pre-commit-config.yaml`) and a CI workflow
  (`.github/workflows/security-scans.yml`).

### Added (final experiments, 2026-10-15 to 2026-10-18)

- Local CPU runners for the BiLSTM-CRF baseline (seeds 42 to 44, all five AfriADR languages) and
  the published-number calibration rerun (`results/bilstm_crf_baseline_3seed.json`,
  `results/reproduce_ayoola_yad*.json`).
- GPU server runs of seeds 45 and 46 for all five languages, aggregated with seeds 42 to 44 into
  `results/train_5seed.json` (`scripts/aggregate_seeds.py`). Every seed ranks the languages the
  same way: Igbo, Wolof, Yorùbá, Fon, Ghomálá'.
- Scoring with and without skeleton projection (`results/projection_on_off.json`) and a word-
  and mark-level error analysis (`results/error_analysis.json`).
- Ewe at 10 epochs over seeds 42 to 44 (DER 0.645 ± 0.075), ByT5-base on Yorùbá (DER 0.0890
  against 0.0946 for ByT5-small) and one joint model for all five languages (lower DER in 14 of
  15 language-seed pairs), summarised in `results/extra_runs_summary.json`. The joint training
  code is on the `gpu-runs` branch and still has to be merged.

### Added (paper tooling and data audits, 2026-10-19)

- New install extra `pip install -e ".[paper]"` (matplotlib) for the paper's figures.
- `scripts/make_paper_figures.py` and `scripts/_paper_diagrams.py` draw Figures 1 to 7 from
  `results/` into `paper_figures/` (vector PDF and 300 dpi PNG). `scripts/index_paper_figures.py`
  writes `paper_figures/README.md`, which lists each figure's section, drawing function, inputs,
  sizes and smallest text, with the journal's artwork rules; `tests/test_paper_figures_index.py`
  fails when it is stale.
- `scripts/render_paper_html.py` builds an HTML reading copy of `PAPER_DRAFT.md` with the
  paragraphs changed since a given date highlighted.
- Data audits: `scripts/afriadr_diacritic_coverage.py` (94.9% to 99.8% of AfriADR training
  sentences carry a mark, not all of them), `scripts/afriadr_length_audit.py` (test references
  longer than the 511-byte limit: 32 Fon, 18 Yorùbá, 11 Wolof) and `scripts/length_cut_effect.py`
  (that cut raises DER by at most 0.016 for Wolof and less elsewhere).

### Changed (paper and README, 2026-10-19)

- `PAPER_DRAFT.md` rewritten in plain language and checked claim by claim against `results/` and
  the code; references audited against Crossref and six method references added. Corrections:
  adding a language takes a config file, a data loader and a run script, and the run scripts do
  not yet read the configs; the joint model's language tag cuts two Fon sentences, not four; DER
  counts marked letters, not marks; the language model's diacritic precision shares DER's
  alignment limitation, so its gap on the marks alone is unmeasured; complexity density is marks
  per letter.
- `README.md`: results updated to five seeds; the joint model, ByT5-base and three-seed Ewe
  added; the claim that a language is "a config file" corrected; the paper tooling and the
  511-byte limit documented.
