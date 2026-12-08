# Handoff Log

Shared status log for switching between Claude (Claude Code) and Devin on this project.
Whichever agent is picking up work, read the top entry first. Whichever agent just made
progress, add a new entry at the top before ending the session — don't wait to be asked.

Each entry: date, agent, branch worked on, what changed, what's next, anything the other
agent needs to know before touching the repo (open decisions, things mid-flight, gotchas).

**New to this project, or starting a fresh session? Read [`START_HERE.md`](START_HERE.md)
first.** It is a one-page snapshot of the project, its current state, open work, and the rules
for working here. This log is the detailed history behind it.

---

## 2026-10-18 (41) — Claude (Claude Code) — extra GPU runs done: joint model, ByT5-base, Ewe seeds

**Branch:** `development`. Not pushed. The code ran from `gpu-approved` 8077dc0, after the
user merged PR #30 (Ewe seed and model-size options) and PR #31 (joint script). Results are in
`results/gpu/<job>/`, each with a `PROVENANCE.json`. The summary is
`results/extra_runs_summary.json` (`scripts/summarize_extra_runs.py`).

**Joint model (#25), one ByT5-small for all five languages, seeds 42-44.** Inputs carry a
`<lang> ` prefix. The five training splits are pooled for 5 epochs: the same data and
updates as the five separate models combined. The checkpoint is chosen by the mean of the
per-language validation CERs.
- DER, joint vs separate (same seeds):
  - ibo 0.0572 vs 0.0596
  - wol 0.0729 vs 0.0852
  - yor 0.0926 vs 0.0938
  - fon 0.3188 vs 0.3300
  - bbj 0.3786 vs 0.3888
- The joint model is lower in 14 of 15 language-seed pairs. The exception is yor seed 42:
  +0.1%, a tie. The mean relative change is -5.1%.
- Exact sign-flip test over the 15 pairs: p = 0.0001. The pairs share a model within each
  seed, though, so the conservative unit is the seed. All 3 seeds favour the joint model
  (-5.5%, -5.7%, -4.2%); with n = 3 the smallest possible p is 0.25.
- The ranking (ibo < wol < yor < fon < bbj) is the same in all three seeds.
- CER and F1 move the same way. The largest change is bbj F1, 0.598 → 0.624.
- No raw output echoed the tag.

**ByT5-base on yor, seeds 42-44:** DER 0.0890 ± 0.0008 vs ByT5-small 0.0946 ± 0.0014 (5 seeds).
Every base seed beats every small seed. The ranking is unchanged.

**Ewe at 10 epochs, seeds 42-44:** DER 0.634, 0.576 and 0.724, mean 0.645 ± 0.075. That spread
is far wider than any main language's.

**Incident:** after PR #30, the runner checked the first new job with its old code and rejected
it. It only updates its own code when it starts a job. Fixed by queuing a `gpu_status` job first
(`handoff/gpu_runner/decisions.tsv` V4). A structural fix (update at the start of every cycle) is
still open. The runner is now idle and the user has not decided whether to stop it. Thirteen
checkpoints are kept on the server: 10 per-language and 3 joint.

**Open decision for the user:** in the paper, the joint model can be either a supporting
result or the headline system. **Parked by the user until 2026-10-19.** Do not draft paper
edits before they decide. **Start from `handoff/POSITIONING_NOTES_2026-10-18.md`.** It covers
where the debate is, three possible angles, the venues, and a paper to check first (Chen et
al. 2024).

**To do later (user, 2026-10-18): publish the server's models on HuggingFace (run plan #26).**
The user expects these models to matter a lot. 13 checkpoints are kept on kla-ac-gpu-02:
- 10 per-language ByT5-small: `~/gpu-runner/work/checkpoints/0004-seeds-45-46/<lang>_seed45|46`
- 3 joint: `~/gpu-runner/work/checkpoints/0010..0012-*/joint_seed42|43|44`

The ByT5-base yor checkpoints were not kept.

Open questions for the user before any upload:
- Which models go up.
- AfriADR's licence for derived models.
- Model cards.
- Public or gated.
- How the files leave the server. A HuggingFace token on the org server is a new
  credential there; the mailbox's 50 MB file cap rules it out as a route.

Paper §9.1 currently says the checkpoints are "planned but not yet" released.

---

## 2026-10-18 (40) — Claude (Claude Code) — five-seed aggregation, #21 and #20 analyses

**Branch:** `development`. Not pushed. All the numbers below come from committed scripts.

**Five seeds, `results/train_5seed.json` (`scripts/aggregate_seeds.py`):**
- All five seeds rank the languages the same way: ibo < wol < yor < fon < bbj.
- Five-seed DER: ibo 0.0602 ± 0.0030, wol 0.0866 ± 0.0029, yor 0.0946 ± 0.0014,
  fon 0.3301 ± 0.0029, bbj 0.3873 ± 0.0079.
- Wolof's worst seed (0.0898) is still below Yorùbá's best (0.0927).
- §6 is unchanged: DSS ρ 0.8, p 0.133; DTS 0.7, p 0.233; RS and density 0.5, p 0.450.
  The script reproduces the draft's p-values.
- Pooling is valid: seeds 45-46 were projected exactly as `generate_predictions` projects
  seeds 42-44.

**#21, `results/projection_on_off.json` (`scripts/projection_on_off.py`):**
- AfriADR's bbj references contain 3,999 U+00A0 no-break spaces that the inputs lack; wol
  has 233 and fon 3. Raw CER counts each one, so it shows projection "hurting" bbj.
- **User decision:** keep Table 2 as reported and add a short note on the artifact's size.
  - bbj CER is about 0.126 raw and 0.086 with whitespace collapsed (seeds 45-46).
  - wol CER is 0.0084 raw and 0.0072 collapsed.
  - DER and diacritic F1 are unaffected.
  - The evaluator already corrects for this in SVR (`_to_letter_units` docstring).
- With whitespace collapsed, projection makes no bbj, fon or ibo sentence worse. It lowers
  CER in fon (0.085 vs 0.108), wol (0.007 vs 0.024) and yor (0.048 vs 0.052).

**#20, `results/error_analysis.json` (`scripts/error_analysis.py`):** test words split by
how their undiacritized form appears in training.
- bbj: 71% of words are ambiguous (two or more spellings in training) and cause 67% of the
  errors. fon: 72% of words and 75% of the errors.
- When the reference is the majority spelling, the model gets it right 88-93% of the time.
  When it isn't, only 20-21%. Most wrong ambiguous words come out as the majority spelling.
- Share of ambiguous words that need a non-majority spelling (model-free):
  - bbj 0.34 and fon 0.36
  - yor 0.19
  - ibo 0.08 and wol 0.08
- Mark level: bbj errors are mostly contour tones collapsed to acute (circumflex → acute
  1417, caron → acute 559). fon errors are low/high swaps (grave ↔ acute).
- **User decision:** do both the word-level and mark-level analyses, word-level first.

**Next:** draft the paper edits (paper-writing-coach standard) in `PENDING_PAPER_EDITS.md` for
the user to review: five seeds in Table 2, §4.4, §5.1 and Figure 3; the NBSP note; #21
(new appendix); #20 (new §5.5).

---

## 2026-10-18 (39) — Claude (Claude Code) — GPU runs #19 and #23 done, results saved

**Branch:** `development`. Not pushed.

**#19, `results/gpu/0003-ewe-5ep/`:** Ewe at 5 epochs, CER selection, one seed. Took 23.8 min
with no errors.
- CER 0.0111 → 0.0101, DER 1.000 → 0.761, diacritic F1 0.00 → 0.34.
- The earlier 10-epoch run (`results/train_ext_t14.json`) reached CER 0.0097 and F1 0.45.

**#23, `results/gpu/0004-seeds-45-46/`:** seeds 45 and 46 for all five languages. Took
345.2 min with no errors.
- Every projected score and run time is inside the seeds 42-44 range in
  `results/train_3seed.json` (checked by the cloud watcher; see `watcher_report.md`).
- The folder holds 10 prediction files with and without projection, which feed #20 and #21.
- The 10 checkpoints are kept on the server under
  `~/gpu-runner/work/checkpoints/0004-seeds-45-46/` (for #26).
- `PROVENANCE.json` in each folder records the code commit (7462e4c, `gpu-approved`), the
  server and GPU, the times, the source mailbox commit, and a SHA-256 for every file.

**Finding for #21 (projection on/off):** projection *raises* CER for `bbj`:
- `bbj`: 0.126 and 0.129 with projection, 0.114 and 0.117 without.
- `fon`, `wol` and `yor`: projection lowers CER.
- `ibo`: projection makes almost no difference.
- DER is identical with and without projection in every language.

The appendix and §5.5 need to explain this; it is not an error.

**Next:**
1. Re-aggregate five seeds and recompute the §6 permutation p-values.
2. Error analysis (#20) and projection scoring (#21) from the saved predictions.
3. The parked paper edits.
4. Server: the runner is idle. The user decides when to stop it and clean up the checkpoints.

---

## 2026-10-17 (38) — Claude (Claude Code) — GPU runs now go through the mailbox

**Branches:** `gpu-runs` (pushed) and `gpu-approved` (at 7462e4c after the user merged PRs #28
and #29). `development` is unchanged and not pushed.

**What exists:** the mailbox runner, documented in `docs/GPU_RUNNER.md` on `gpu-runs`. Claude
puts job files in the private repo `atwine/afrinorm-gpu-mailbox`. Cron on kla-ac-gpu-02 runs
them on GPU 1, using only code from `gpu-approved`, and pushes back status, logs and results.
No AI runs on the server. Only the user merges into `gpu-approved`; a laptop hook enforces this.
When the laptop is off:
- A GitHub Action in the mailbox opens an issue (a phone push) when a job ends, or when the
  runner is quiet for 2 hours.
- The hourly cloud routine "AfriNorm GPU mailbox watch" writes `reports/<id>.md`.

**Done:**
- Dummy trial 0001 (GPU check): "CONFIRMED same card".
- Dummy trial 0002 (Ewe, 1 epoch): done in 7.2 minutes, 1563 predictions. The model learned
  nothing in 1 epoch, which was expected.

**Running and queued:**
- `0003-ewe-5ep` (run plan #19) started 16:10 UTC.
- `0004-seeds-45-46` (#23: bbj, fon, ibo, wol and yor; predictions and checkpoints kept;
  10-hour limit) follows it.

**Next:**
- Copy `results/0003-*` and `results/0004-*` from the mailbox into `results/`, then update
  `PENDING_PAPER_EDITS.md`.
- The Linux symlink tests are still unverified on the server.

**Reuse:** a template repo for other projects, `atwine/gpu-mailbox-template` (see its PLAYBOOK.md).

---

## 2026-10-16 (37) — Claude (Claude Code) — overnight CPU batch finished (#17, #18, #15)

**Branch:** `development`. Not pushed.

**What ran:** the batch from entry 36, all against commit `abfefdd` with a clean tree. The laptop
restarted overnight during `fon` seed 44; `C:\Users\ic\afrinorm_local_runs\run_batch_resume.ps1`
reran only the unfinished steps (finished seeds were skipped). Batch done 2026-10-16 11:18.

**#17, `results/reproduce_ayoola_yad_nfd.json`:** the calibration rerun reproduces
`results/reproduce_ayoola_yad.json` exactly (all differences 0.0; 141 min on CPU). NFD does not
explain the Table 4 CER gap: CER is 0.111 under NFC and 0.096 under NFD, against the published
0.3485. §5.3 must report the hypothesis as tested and ruled out (see `PENDING_PAPER_EDITS.md`).

**#18 and #15, `results/bilstm_crf_baseline_3seed.json`:** BiLSTM-CRF, 8 epochs, seeds 42-44,
all five languages. DER mean ± sample std, with ByT5 from `results/train_3seed.json`:

| lang | BiLSTM-CRF | ByT5 |
|---|---|---|
| ibo | 0.079 ± 0.022 | 0.060 ± 0.002 |
| wol | 0.124 ± 0.006 | 0.085 ± 0.003 |
| yor | 0.148 ± 0.006 | 0.094 ± 0.001 |
| fon | 0.305 ± 0.003 | 0.330 ± 0.004 |
| bbj | 0.422 ± 0.052 | 0.389 ± 0.003 |

- The `ibo`/`yor` seed-42 rerun matches `results/bilstm_crf_baseline.json` exactly (DER, CER, WER).
- `ibo` and `bbj` are seed-sensitive in DER only (CER spread ≤0.002); seed 42 was the best seed
  for both. The single-seed `ibo` "nearly ties ByT5" note in `bilstm_crf_baseline.json` does not
  hold over three seeds.
- `fon`: BiLSTM-CRF beats ByT5 on every seed.
- Wall-clock times are not usable as a cost measure: identical work took 33-104 min (`ibo`) and
  18-60 min (`wol`) depending on what else the laptop was doing.

**What's next:** the paper edits these results require are parked in section 1A of
`handoff/PENDING_PAPER_EDITS.md`; the user plans to resume paper work later on 2026-10-16 or the
following week. No GPU runs on 2026-10-16 (user); the GPU decisions remain in
`handoff/RUN_PLAN.md`. GitHub issues #15, #17 and #18 are still open on GitHub.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (36) — Claude (Claude Code) — local run scripts; overnight CPU batch started

**Branch:** `development`, direct commit. Not pushed.

**What changed:**
- `scripts/train_bilstm_crf_local.py` (new): multi-seed BiLSTM-CRF on the local CPU, any
  languages and seeds, resumable, records git commit per run, keeps per-sentence predictions
  outside the repo.
- `scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py`: `--work-dir` (default still
  `/kaggle/working`), skips the Kaggle install when not on Kaggle, `--max-test-samples` for smoke
  tests, records elapsed time.
- `scripts/rescore_yad_nfd.py` (new): CER/WER under NFC and NFD for issue #17, plus a
  rerun-versus-committed comparison.
- `tests/test_local_run_scripts.py` (new, 4 tests).

**Running now (started 2026-10-15 14:17, on the user's laptop):**
`C:\Users\ic\afrinorm_local_runs\run_batch.ps1`, steps in order: #17 calibration rerun and NFD
rescoring, #18 `ibo`/`yor` seeds 43-44, #15 `bbj`/`fon`/`wol` seeds 42-44, then `ibo`/`yor`
seed 42 rerun (reproducibility check). Expected to finish about 02:15. Progress:
`C:\Users\ic\afrinorm_local_runs\logs\progress.log`. Outputs: `results/reproduce_ayoola_yad_nfd.json`
and `results/bilstm_crf_baseline_3seed.json` (uncommitted until the user has seen them);
predictions stay in `C:\Users\ic\afrinorm_local_runs\`. Rerunning the script resumes.

**What's next:** review the results, commit them, then the GPU decisions in `handoff/RUN_PLAN.md`.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (35) — Claude (Claude Code) — paper edits paused; run plan written

**Branch:** `development`, direct commit. Not pushed.

**Decision (user):** pause changes to `PAPER_DRAFT.md` until the remaining experiments have run,
because their results may change what the paper says. Paper work resumes only where it unblocks
or follows a run.

**What changed:**
- `handoff/PENDING_PAPER_EDITS.md`: everything drafted or found but not applied. It holds the
  §5.1 and §6 corrections for the confounded Wolof/Yorùbá claim (full text), the
  `COMPLEXITY_PROFILE.md` fix, the reference-audit fixes, content gaps, and a table of which
  sections each planned run will change.
- `handoff/RUN_PLAN.md`: what is left to run, local CPU versus GPU server, prep needed, and time
  estimates from recorded timings. Key facts: only GPU 1 on `kla-ac-gpu-02` is ours, and the
  server pulls code from GitHub, so new script changes need a push first.

**What's next:** the user decides on the push, on seeds 45/46 (#23) and on the optional runs;
then prep the scripts (local runner for BiLSTM-CRF, local paths for the calibration rerun,
prediction saving in `train_3seed_server.py`, Ewe epoch override) and start the runs.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (34) — Claude (Claude Code) — reference audit, literature search, novelty restated

**Branch:** `development`, direct commit. Not pushed.

**Reference audit** (`fasttrack-reference-audit` skill, FastTrack connector): all 16 references
exist; 4 have errors (Ayoola given name, Reasat first author, Siminyu co-author spelling,
Stankevičius author count); 7 need a human to open the paper. Details in `START_HERE.md`
section 6. Those fixes are **not** applied yet.

**Literature search** (Consensus plus FastTrack duplication test, gap saturation and topic
debate): the old "every African language … one-off" and "no prior work packages this recipe"
claims did not hold (De Pauw 2007, Scannell 2011, Chen et al. 2024; Náplava 2018/2021 for
non-African languages). Chen et al. 2024 also found MT quality unaffected by removing diacritics,
which contradicted "measurably degrade every one of those tasks". The user chose the
"neural-era successor" framing with the evaluation protocol as the second contribution.

**What changed:**
- `PAPER_DRAFT.md`: abstract, Section 1, Section 2 and Section 8 rewritten with the
  `paper-writing-coach` skill (mean sentence length 14–19 words, was 29–41). Contributions are
  named (system, evaluation, analysis), so "first contribution" in §3, §5.4, §7 and the Figure 2
  spec now say "system contribution".
- 7 references added, each confirmed against Crossref/OpenAlex: De Pauw et al. 2007, Scannell
  2011, Chen et al. 2024, Gali and Muhammad 2026 (Yo-ByT5), Toyin et al. 2026, Náplava et al. 2018
  and 2021. Náplava 2018's twelve languages were read from the paper (none African).
- No availability sentence in the abstract until the user answers review question 3.

**Found, not fixed:** the §5.1 claim that a single seed swapped Wolof and Yorùbá is confounded
(different `max_length` and checkpoint selection). See `START_HERE.md` section 6.

**What's next:** the user picks: §5.1 correction, the audit's reference fixes, §5.2 LLM-debate
paragraph, CPU experiments (#17, #18).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (33) — Claude (Claude Code) — readiness audit; four wording fixes

**Branch:** `development`, direct commit. Not pushed.

**Audit:** the user asked whether the paper is near submission. It is not. Every number in
Tables 1 to 5 and Appendices A, B and D was recomputed from `results/` and matches; the §6
Spearman values and permutation p-values were rechecked by hand (closes review item 10). Three
new problems: no checkpoint or per-sentence prediction survives (the server harness deletes
checkpoints after scoring), so #20, #21 and HuggingFace publishing need retraining; the Ewe
epoch reasoning used the test split's 63% where the training split is 51%; Appendix C claimed
the LLM predictions were saved. The full list of what remains is in `START_HERE.md` section 6.

**What changed (user-approved scope, no decisions needed from the user):**
- Section 5.4 and abstract: Ewe exposure now uses the training split (1,035 of 2,026 sentences,
  51%); 10 epochs gave about 93% of `bbj`'s exposure, parity needed about 10.8.
- Section 5.2 now points to Appendix C for the prompt; Appendix C no longer claims predictions
  are stored in `results/zeroshot_llm/`.
- Dangling references: §4.4 no longer cites Section 2 for "single-seed results are the norm"
  (Section 2 never said it; the claim was dropped rather than sourced); §6 no longer mentions
  "an earlier version of this analysis" and anchors the single-seed comparison to §5.1
  (values in `COMPLEXITY_PROFILE.md`); §5.1 now points to Appendix B; Figures 2, 3, 5 and 6 are
  referenced in the text. Optional Figure 4 left unreferenced until the user decides to keep it.
- The "89–98%" in §4.2 now has a source: new `scripts/ngram_constraint_audit.py` writes
  `results/ngram_constraint_audit.json` (88.7% `ibo` to 98.4% `fon`); 3 new tests.
- `START_HERE.md` and `PAPER_REVISION_PLAN.md` updated to match.

173 tests pass, ruff clean.

**What's next:** the user picks. Likely: full reference audit plus the literature search for the
absence claims; the three review questions; #17/#18 on CPU; a decision on one combined GPU
session.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (32) — Claude (Claude Code) — Bambara DER error found and fixed in the paper

**Branch:** `development`, direct commit. Not pushed (the user asked for no push).

**What changed:** fixed writing-review item 1. Bambara's DER of 0.0 in `results/train_ext.json`
is not a perfect score: the MAFAND-MT Bambara test split has no combining marks (`ɛ`, `ɔ`, `ɲ`,
`ŋ` are base letters), so DER has an empty denominator and `metrics.py` returns 0.0 by default.
The "86% undiacritized" figure came from the mislabelled `fraction_test_examples_with_zero_diacritics`
field, which measures input == reference; the other 14% of Bambara sentences differ only by
non-breaking spaces. Twi's test split has a single marked letter, so its DER of 1.0 is one
missed mark.
- New `scripts/mafand_diacritic_coverage.py` writes `results/mafand_diacritic_coverage.json`
  (marked sentences and letters per language and split); 2 new tests.
- `PAPER_DRAFT.md`: Section 5.4 paragraph rewritten; abstract, Figure 5 spec and caption, and
  Section 7 wording ("informally written" was wrong, MAFAND-MT is translated news) corrected;
  Section 9.1 maps the new results file.
- `results/train_ext.json`: added `_meta.correction_2026_10_15`; recorded scores untouched.
- Corrected the 86% figure in `README.md`, `docs/DEVELOPMENT.md`, the `train_ext.py` docstring
  and `START_HERE.md`. Left as historical records: `CHANGELOG.md`, `PHASE1_TRAINING_RESULTS.md`,
  `PAPER_OUTLINE.md`, `TASKS.md`, task briefs, and `WRITING_REVIEW_2026-10-01.md`.

170 tests pass, ruff clean.

**What's next:** the user picks. Open from `START_HERE.md` section 7: journal choice (#27) and
the review's 3 questions, triage of review items 2 to 14, then #17/#18/#19.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (31) — Claude (Claude Code) — security scanners set up and run once; nothing pushed

**Branch:** `development`, direct commit. The user asked for the scans but **no push** yet.

**What changed:** ran the `security-scans` skill. Added `.pre-commit-config.yaml` (gitleaks on
every commit, hook installed) and `.github/workflows/security-scans.yml` (gitleaks over full
history, pip-audit, Semgrep on every push; npm job dropped, no JavaScript). Since CI cannot run
without a push, every scanner was run locally instead:
- gitleaks: current files and the whole history across all branches are clean. The hook
  refused a test commit carrying a fake GitHub token.
- Semgrep (same Docker image as CI): one false alarm in `src/afrinorm/data/mafand_mt.py`
  (`urlretrieve` with a URL built from a fixed host plus allowlisted values), suppressed with
  `# nosemgrep` and a reason. Now exits 0 with `--error`.
- pip-audit: 49 holes in `requirements-kaggle.txt` (old minimum pins, never what actually ran),
  7 distinct holes in `scripts/server_requirements_pin.txt` (torch 2.10, transformers 5.0,
  accelerate 1.13). All serious ones need an attacker-supplied model or checkpoint; the project
  only loads `google/byt5-small`, its own checkpoints and one Masakhane model. Real exposure is
  `afrinorm restore --checkpoint <untrusted repo>` on transformers below 5.3.
- Local `.venv` only (not tracked): upgraded urllib3, multidict and setuptools to their fixed
  versions; `pip check` clean, 168 tests pass. accelerate 1.14.0 has no fix released yet.

Full triage: `handoff/SECURITY_SCANS_2026-10-15.md`. `START_HERE.md` updated to match.

**Waiting on the user (not decided here):** whether to upgrade the pinned torch/transformers
(September showed newer versions break generation, so this needs GPU re-testing); how to stop
the CI `python-deps` job failing on every push (the `+cu128` pins are not on PyPI, and the
Kaggle pins carry 49 holes; options listed in the triage file); and the parked T13 worktree,
where commits are now refused until its branch gets `.pre-commit-config.yaml`.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-10-15 (30) — Claude (Claude Code) — handoff snapshot: START_HERE.md, untracked review committed

**Branch:** `development`, direct commits (docs plus one lint fix; no behaviour change).

**What changed:** first session in about a month. Audited the repo before the user starts a
fresh session on a different model:
- Added `handoff/START_HERE.md`, a one-page entry point (project, objective, state, file map,
  open issues, rules, environment, first steps). This log was 31 entries and about 100 KB with
  no single overview.
- Committed `handoff/WRITING_REVIEW_2026-10-01.md`, which had been sitting untracked since
  2026-10-01. It holds 14 findings about `PAPER_DRAFT.md` from an independent writing review,
  plus 3 questions for the user. None is in the issue tracker yet.
- Re-checked the review's biggest claim and confirmed it: `PAPER_DRAFT.md` lines 493 to 494 say
  Bambara DER stayed "at or near 1.0", but `results/train_ext.json` records 0.0 before and after
  training. Also noted that an exact 0.0 is odd when 14% of Bambara test sentences carry
  diacritics; worth explaining before the sentence is rewritten.
- Fixed the only ruff finding (import order in `scripts/kaggle/version_check/version_check.py`).
  `pytest`: 168 passed. `ruff check .`: clean.

**Not pushed.** The user's global push hook needs `.pre-commit-config.yaml` and
`.github/workflows/security-scans.yml`, and this repo has neither. Run the `security-scans`
skill (or get the user's opt-out) and ask before pushing.

**What's next:** user decisions first (journal #27, the review's 3 questions), then the
confirmed Bambara fix, triage of the other 13 review items, and the cheap experiments
#17/#18/#19. Full list in `START_HERE.md` section 7.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

---

## 2026-09-16 (29) — Claude (Claude Code) — filed GitHub issues for every remaining PAPER_REVISION_PLAN.md item

**Branch:** `development` (issue tracker only, no file changes to `PAPER_DRAFT.md` itself beyond
adding issue links to `handoff/PAPER_REVISION_PLAN.md`).

**What changed:** every remaining `todo`/`in progress` item in `handoff/PAPER_REVISION_PLAN.md`
now has its own detailed GitHub issue, so the next work session can start directly from the
tracker instead of re-reading the whole plan file:

- [#16](https://github.com/atwine/afrinorm/issues/16) P0.2 — strip drafting scaffolding
- [#17](https://github.com/atwine/afrinorm/issues/17) P1.2 — NFD-vs-NFC CER gap hypothesis test
- [#18](https://github.com/atwine/afrinorm/issues/18) P1.6 — matched 3-seed BiLSTM-CRF (`ibo`/`yor`)
- [#19](https://github.com/atwine/afrinorm/issues/19) P1.8 — Ewe ablation (selection vs. epochs)
- [#20](https://github.com/atwine/afrinorm/issues/20) P2.1 — per-mark error analysis, new §5.5
- [#21](https://github.com/atwine/afrinorm/issues/21) P2.2 remainder — skeleton-projection ablation
- [#22](https://github.com/atwine/afrinorm/issues/22) P2.4 — generate the 5 scaffolded figures
- [#23](https://github.com/atwine/afrinorm/issues/23) P3.1 — seeds 45/46 for all 5 languages
- [#24](https://github.com/atwine/afrinorm/issues/24) P3.2 — 3-shot LLM condition
- [#25](https://github.com/atwine/afrinorm/issues/25) P3.3 — joint multilingual model
- [#26](https://github.com/atwine/afrinorm/issues/26) P3.4 — public artifacts at submission
- [#27](https://github.com/atwine/afrinorm/issues/27) — target journal decision (was only a
  "shortlist" note in the plan, not previously tracked as an actionable item)

Each issue has Why/Scope/Files sections, exact file paths and commands where applicable, and
cross-references to related open issues (#18 vs. #15's different BiLSTM-CRF scope; #26 vs. #14's
broader polish scope). `handoff/PAPER_REVISION_PLAN.md` now links each item to its issue number.
P0.1 and P0.3 (already `done`) and P2.3/P2.5/P2.6 (already `done`) were not filed, since there's
nothing left to track for them.

**What's next:** pick up from the issue tracker. Highest-value next items per the plan's own
"P1 items are cheapest per point of score" ordering: #17 (P1.2), #18 (P1.6), #19 (P1.8) — all
either CPU-only or a small amount of GPU time — before the larger P2/P3 GPU work.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>

---

## 2026-09-15 (28) — Codex — P2.5 data, licensing, ethics, and compute statement completed

**Branch:** `development`, uncommitted documentation changes; no code changes.

**What changed:** expanded `PAPER_DRAFT.md` Section 9 into four explicit subsections covering
data/code availability, licensing, ethics and community involvement, and compute. Upstream
licences were checked against the current primary repositories: AfriADR declares Apache-2.0;
MAFAND-MT declares its dataset CC BY-NC 4.0 and warns that underlying French/English news sources
have differing terms. Its repository also contains a top-level GPL-3.0 licence while the README
describes its Hugging Face-based code as Apache-2.0; the paper reports that unresolved software-
licence scope rather than guessing which notice controls. The paper now
also explains that Bamádába was excluded because no explicit reuse licence was found and that
no suitable Twi source was identified.

The ethics statement says exactly what this study did and did not do: it used existing public
text, recruited no participants, collected no new private or sensitive data, conducted no new
annotation, and did not perform new speaker or community evaluation. The repository records no
institutional review or approval, so the manuscript flags formal exemption/determination as an
author confirmation with the institution and eventual target journal. It identifies community
review as necessary before deployment rather
than implying that automatic benchmark scores establish acceptability to speakers.

The compute statement sums every committed artifact with an explicit elapsed time: 17.3
GPU-hours across final and development training runs, plus 2.2 CPU-hours for the BiLSTM-CRF.
It labels this a lower bound because several smoke, failed/OOM, rescoring, calibration, and LLM
inference runs lack complete timings. P2.5 is marked done in `PAPER_REVISION_PLAN.md`, and the
T15 summary row is updated.

**What's next:** P1.2 (NFD calibration test), P1.6 (matched-seed BiLSTM-CRF), P1.8 (Ewe
ablation), and generation of the P2.4 figures. P0.2 remains intentionally deferred until
submission preparation.

**Open decisions / things to know:** the target journal has not yet been selected. Its exact
wording and placement requirements for ethics, data, code, competing-interests, funding, and
author-contribution statements must be checked when the venue is chosen. The section reports
facts but does not claim that a journal or institution has formally determined the work exempt.

---

## 2026-09-15 (27) — Claude (Claude Code) — paper figure slots and reproducible drawing specs added

**Branch:** `development`, commit `c6ea758` (docs only, no figures generated yet).

**What changed:** `PAPER_DRAFT.md` now has five explicit figure placeholders with draft
captions, drawing instructions, and the committed source data for each: the pipeline
architecture (Figure 2), main three-seed results (Figure 3), optional baseline comparison
(Figure 4), corpus diacritic coverage (Figure 5), and complexity-versus-DER scatter plots
(Figure 6). `handoff/PAPER_REVISION_PLAN.md` now records exactly what remains to replace each
placeholder with a reproducible figure. No result, interpretation, or source artifact changed.

**What's next:** generate Figures 2, 3, 5, and 6 from the supplied specifications and data.
Figure 4 is optional and is best finalized after P1.6 produces matched three-seed BiLSTM-CRF
results. Other near-term journal tasks remain P1.2 (NFD calibration test), P1.8 (Ewe ablation),
and P2.5 (data availability, licensing, ethics, and compute statement).

**Open decisions / things to know:** the placeholders are planning scaffolds, not finished
figures. Remove each placeholder block only when its real figure and final caption replace it.

---

## 2026-09-15 (26) — Claude (Claude Code) — P0.1 resolved: Malema et al. (2022) citation confirmed

**Branch:** `development`, direct commit (docs only, no code changes).

**What changed:** the last P0 blocker in `handoff/PAPER_REVISION_PLAN.md` is closed. The
Northern Sotho citation flagged `author = {Malema, ???}` since the citation-verification pass
is now real: "Automatic Diacritic Restoration for Northern Sotho," *International Journal of
Computational Linguistics* 13(4), 2022, authors Gabofetswe Alafang Malema, Moffat Motlhanka,
Boago Okgetheng (University of Botswana, Dept. of Computer Science). Found via Consensus search
on the paper's own abstract (which independently matches the rule-based,
morphological-analyzer-plus-diacritic-dictionary description already in `PAPER_DRAFT.md` §2),
then cross-checked the author list against DBLP, ACL Anthology author profiles, and the same
three authors' prior co-authored Setswana POS-tagging work -- three independent points of
agreement, not a single unverified source. Updated `PAPER_DRAFT.md`'s BibTeX entry (`@misc` ->
`@article`, full author list, journal/volume/number) and its References "Verification note".

**Known gap:** could not confirm the exact page range -- `cscjournals.org` blocks automated
fetches (Cloudflare challenge, confirmed via both WebFetch and the browser tool). `pages` field
is intentionally left out of the BibTeX rather than guessed. Whoever finalizes the reference
list should open the publisher page directly in a browser and fill it in.

**What's next:** P0 is now fully clear (P0.2, stripping drafting scaffolding, is explicitly
"do last, at submission prep," not before). Remaining `todo` items are all P1-P3 (GPU time or
new scripts) per entry (25) above.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>

---

## 2026-09-15 (25) — Claude (Claude Code) — 4 quick-win items from PAPER_REVISION_PLAN.md: appendices A/B/C/D

**Branch:** `development`, direct commit (docs only, no code changes).

**What changed:** picked the four `todo` items in `handoff/PAPER_REVISION_PLAN.md` that needed
no GPU and no new experiments -- pure transcription/assembly from data that already existed --
and closed them out:
- **P1.7 (hyperparameter table):** new Appendix A. Pulled `TrainConfig` defaults from
  `src/afrinorm/models/byt5.py`, confirmed `train_3seed_server.py` doesn't override
  `max_length` (512 for every T9 language, not the 256/512 split the plan worried about --
  that split only applies to `rescore_no_ngram.json`, a different run) or batch size (8/8,
  matching what the paper already claimed), pulled optimizer/scheduler defaults (HF
  `Seq2SeqTrainingArguments` un-overridden: `adamw_torch`, linear, no warmup, no weight decay),
  hardware from HANDOFF entry 21 (2x A100 80GB), version pins from
  `scripts/server_requirements_pin.txt`, and per-language wall-clock from
  `results/train_3seed.json`'s `elapsed_minutes`.
- **P2.3 (full-metric appendix):** new Appendix B. Transcribed WER, WDER, BLEU, ChrF, diacritic
  precision (mean $\pm$ std, 3-seed) for all 5 languages from `train_3seed.json`'s `aggregated`
  block -- Table 2 already has DER/CER/F1/SVR, recall is omitted since it's exactly 1-DER.
- **P2.6 (zero-shot prompt appendix):** new Appendix C. Copied `PROMPT_TEMPLATE` verbatim from
  `scripts/zeroshot_llm/zeroshot_llm.py`.
- **P2.2, NFC-ablation half only** (the skeleton-projection half needs a rescoring run, left
  `todo`): new Appendix D, referenced from a new sentence in Section 3. Numbers are
  `PHASE1_TRAINING_RESULTS.md`'s existing `bbj` NFC on/off ablation (DER 0.391 -> 0.386) --
  flagged explicitly in the appendix and in Section 3 that this predates the multi-seed
  protocol and isolates normalization's effect only (small, not the primary driver of `bbj`'s
  difficulty), so it isn't confused with Table 2's final number.

**What's next:** the rest of `PAPER_REVISION_PLAN.md`'s `todo` items (P1.2 NFD hypothesis test,
P1.6 BiLSTM-CRF 3-seed, P1.8 Ewe ablation, P2.1/P2.4/P2.5, all of P3) need either GPU time or
new scripts -- none were attempted here. P0.1 (Malema citation) is still `blocked (user)`. Also
pushed 4 pre-existing local `development` commits (Devin's journal-audit pass, entries 23/24)
to `origin/development` that hadn't been pushed yet -- GitHub is now in sync with local.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>

---

## 2026-09-15 (24) — Devin — README restructured for end users; maintainer notes → docs/DEVELOPMENT.md; CHANGELOG caught up

**Branch:** `development` (commit `aab6514`, direct, no worktree — docs only, no code changes).

**What changed:**
- `README.md` rewritten. It had four stale claims: `afrinorm restore` described as "not yet
  implemented" (it has been since T5), training described as running on Kaggle (GPU server
  since entry 21), roadmap naming the AfricaNLP workshop (now a journal), and `evaluate_all`'s
  output listed without precision/recall/F1. New order: centered logo/title/badges → what it is
  → results table (Table 2 numbers) → cross-platform install → train / restore / score
  quickstarts → add a language → roadmap → docs table → attribution → cite → license. States
  up front that **no published checkpoint exists yet**, so a user must train before `restore`
  is useful. Both code snippets were executed against the real package before committing.
- `docs/assets/logo.svg` (new) — green tile, serif "a", gold acute above + underdot below;
  marks drawn as shapes so it renders identically in every font. Swap freely.
- `docs/DEVELOPMENT.md` (new) — everything maintainer-facing that was in the README, preserved:
  repo layout, running tests with `.venv`'s interpreter, server-vs-Kaggle with every operational
  lesson (P100 trap, checkpoint pulls, bootstrap-block duplication rationale, never test on the
  live kernel slug), baselines, branching, one-paragraph project history.
- `CHANGELOG.md` was stopped at the T9/T14 code review. Added: paper drafting
  (`PAPER_OUTLINE.md`/`PAPER_DRAFT.md`, `COMPLEXITY_PROFILE.md` regen), the journal-audit
  fixes from entry 23, and this restructure.
- Anchors fixed in `CONTRIBUTING.md` and `.github/ISSUE_TEMPLATE/new_language.md`
  (`#plugging-in` → `#add-a-language`).

**Gotcha found while writing the README:** `fraction_with_diacritics` — referenced in
`TASKS.md`'s T13 row and entry 21's "open decisions" as "the reusable tool" for auditing a
corpus — **exists only on the blocked T13 branch**, not on `development`. Don't point users or
the paper at it as if it shipped. The README uses an inline `diacritic_marks_in_use` one-liner
instead. If T13 is ever unblocked, that function is the thing to merge first.

**What's next:** unchanged from entry 23 — `handoff/PAPER_REVISION_PLAN.md`, top to bottom.
P0.1 (Malema citation) still needs the user. Nothing pushed to `origin` this session
(development is now ~100 commits ahead).

**Open decisions:** user should eyeball the logo and decide whether the README results table
should also carry the baseline columns (kept to the main result for brevity; they're in
`results/README.md`).

---

## 2026-09-15 (23) — Devin — journal-reviewer audit of the paper; writing-only fixes applied; revision plan written

**Branch:** `development` (direct commits, no worktree — paper prose only, no code changes).

**Context:** the user and a colleague decided to target a **journal** rather than the AfricaNLP
workshop (arXiv preprint still planned). Devin re-audited `PAPER_DRAFT.md` against a journal
bar — read the full draft, verified every table against `results/*.json`, read
`metrics.py`/`byt5.py`/`complexity.py`/`zeroshot_llm.py`, ran the tests (168/168 pass in
`.venv`). Score before fixes: **68/100**. Full findings and the step-by-step plan are in
**[`PAPER_REVISION_PLAN.md`](PAPER_REVISION_PLAN.md)** — read that next, it is the working
issues list for the paper from here on.

**What changed (all in `PAPER_DRAFT.md`):**
- §5.4: fixed the arithmetic error ("37% over the first pass" was actually 27%; 37% is vs. the
  no-op baseline — now states both correctly), showed the 8.7-epoch derivation as a formula,
  and stated plainly that the Ewe run changed two things at once (CER selection + 5→10 epochs)
  so the gain can't be attributed to either alone. Abstract updated to match.
- §5.3: retitled "Partial calibration check" and rewritten. The old text attributed both the
  CER and DER divergence from Ayoola & Olukanmi to "DER has no standard definition" — that only
  explains DER; CER is standardized. Now: separates the two, reports the external checkpoint's
  0.451 skeleton violation rate (was in the JSON, not the paper), and states the NFC-vs-NFD
  character-counting hypothesis for the CER gap as *testable and not yet tested* (→ P1.2).
- §4.3: new paragraph disclosing the harness's known cascade limitation (`metrics.py:25-32`)
  and the `skeleton_violation_rate` diagnostic. Table 2 gained an SVR column; the non-zero
  wol/yor values are explained (U+2026 vs `...` reference artifact, `VALIDATION.md:146`).
  "Nine metrics" → "nine reported, eight independent" (recall ≡ 1−DER).
- §4.4: notes that selection-CER is computed on *unprojected* validation output while test
  scores are post-projection (true per `build_compute_metrics`; not a leak, but reproducibility
  detail).
- §5.2: LLM baseline now states AWQ-INT4 quantization, server-default decoding, single
  zero-shot prompt with no in-context examples; Table 3 gained LLM SVR + precision columns
  (yor stands out: precision 0.61 vs 0.07-0.21 elsewhere); "directly answering an unsettled
  question" softened; "zero API cost" removed; BiLSTM-CRF flagged as single-run vs 3-seed.
- §6: retrospective caveat moved to the *top* (per the outline's own instruction); added the
  `complexity.py:38-47` aggregation-is-our-interpretation caveat; added exact two-sided
  permutation p-values (DSS 0.13, DTS 0.23, RS/density 0.45 — none significant at n=5, said
  so). **Also corrected the RS definition**: the prose said "entropy of the base letter
  distribution alone"; the code computes H(rune | base). Now matches the code.
- Intro: dropped "normalizes orthographic variation" (nothing in the paper evaluates it) and
  "directly comparable to prior published numbers" (contradicted by §5.3). Abstract: "every
  language" → "every African language" (Stankevičius did 12 in one model).
- §7: added the two cheap follow-up experiments (matched-seed BiLSTM, Ewe cer/5-epoch cell) as
  named future work so the limitations are actionable, not just listed.

**What's next, in order (all in `PAPER_REVISION_PLAN.md` with per-item verify steps):**
1. **P0.1 — Malema citation is still `author = {Malema, ???}`** — needs the user's own Scholar
   lookup, or delete the Northern Sotho sentence. Only remaining hard blocker.
2. P1.2 (test the NFD hypothesis, CPU), P1.6 (BiLSTM-CRF ×3 seeds, ~6.5 h CPU overnight),
   P1.7 (hyperparameter appendix, transcription) — no GPU, biggest score gain per hour.
3. P1.8 (one Ewe run: CER selection, 5 epochs, ~20 min GPU) to un-confound §5.4.
4. P2.x (error analysis, existing ablations, full-metric table, figures, data/ethics
   statement, prompt appendix).
5. P3.x (seeds 45/46, few-shot LLM, optional joint multilingual model, public artifacts).

**Open decisions / things to know:**
- Branch cleanup audit was done this session too but the user said **leave the branches
  alone** for now — no deletions made. For the record: 10 branches are fully merged with 0
  unique commits; `agent/codex/t8c-reproduce-ayoola-yad` has 5 superseded commits;
  `agent/codex/t11-bam-twi-better-data-source` is T13 (blocked, has an active worktree).
- `development` is now **~100 commits ahead of `origin/development`** and nothing has been
  pushed since 2026-09-05. Not pushed this session either (standing rule: ask first).
- Tests must be run with `.venv/Scripts/python.exe -m pytest` — the package isn't on the
  system Python's path, and the collection errors that produces look like a real breakage
  but aren't.

---

## 2026-09-15 (22) — Claude (Claude Code) — feature/t9-server-training merged all the way to main

**Branch:** `main` (via [PR #13](https://github.com/atwine/afrinorm/pull/13), merged with the
user's explicit go-ahead).

**What changed:** `feature/t9-server-training` → `development` → `staging` → PR → `main`, the
full standard pipeline, in one session. Second independent review (`open-code-review-delegate`)
run before the PR per standing policy — no new issues found, confirming the medium-effort
review from entry (21) already caught everything real. `main`/`staging`/`development` are all
now in sync with this work. See entry (21) below for the full T9/T14 story (bugs found, real
results, docs updated) — this entry just closes out the promotion.

**What's next:**
1. `feature/t9-server-training` (remote + local) is fully merged and can be deleted —
   routine cleanup, not urgent, matching this project's usual practice of leaving merged
   branches around briefly rather than deleting immediately.
2. **T13 (Bambara/Twi data source) is still blocked** on the user's own decision about
   Bamádába's licensing — untouched, still sitting in
   `../afrinorm-worktrees/codex-t11-bam-twi-better-data-source`, not merged. Tracked separately.
3. Complexity profiling as a pre-registered (not retrospective) prediction for future
   languages — filed as [issue #12](https://github.com/atwine/afrinorm/issues/12), not
   blocking anything, pick up whenever.
4. Everything else GPU-related is done for now (see entry (21)'s "what's next" for the full
   non-GPU remainder: Phase 3 packaging, presentation deck).

**Open decisions / things to know:**
- None new beyond what's already tracked in entry (21) and T13's own status.

---

## 2026-09-15 (21) — Claude (Claude Code) — moved T9 to a real GPU server, fon+bbj done, ibo/wol/yor in flight, T14 queued next

**Branch:** `feature/t9-server-training` (pushed to origin, not yet merged to `development`).

**UPDATE (later same day, 2026-09-15): both T9 and T14 finished cleanly, no errors.**
T9's `ibo`/`wol`/`yor` all completed (DER 0.0596/0.0852/0.0938), merged into
`results/train_3seed.json` alongside `fon`/`bbj` — **T9 is fully done, all 5 AfriADR
languages.** T14 (`ewe`) then ran too: DER **1.0 → 0.634**, a real 37% relative
improvement, committed to `results/train_ext_t14.json`. **Nothing is currently running on
the GPU server** — check `pgrep -fa train_3seed_server.py` / `pgrep -fa train_ext_server.py`
on `kla-ac-gpu-02` to confirm before assuming otherwise. See the (now-historical) rest of
this entry below for the full bug-fixing narrative that got T9/T14 here. **What's next is
item 3 onward** in the numbered list below (branch promotion decision; T13 still blocked).

**What changed:**
- **The user got direct access to a real, dedicated 2x A100 80GB GPU server** (`kla-ac-gpu-02`,
  no Slurm/scheduler, full SSH access, no sudo). Moved T9's remaining work off Kaggle onto it
  -- no more 6h/week GPU quota wall, and dramatically faster (a full 5-epoch/1650-step seed
  takes ~15-36 minutes here vs. Kaggle's ~3.5-3.7 hours).
- **New scripts** (Claude-authored, adapting the existing Kaggle scripts' training logic to a
  directly-cloned-repo environment instead of a Kaggle dataset mount):
  - `scripts/train_3seed_server.py` -- T9's 3-seed reruns, CLI args instead of the Kaggle
    scripts' hardcoded-edit-per-push pattern, resume support (skips seeds already in the
    output JSON), full-traceback capture on seed failure.
  - `scripts/check_server_progress.py` -- one-command status check for a `nohup`'d run:
    process alive?, what language/seed the log was last on, seeds completed so far.
  - `scripts/train_ext_server.py` -- same adaptation for T14 (ewe training improvement),
    **never actually run before this** -- it was written and merged weeks ago but kept
    queuing behind T9 on Kaggle and never got its turn.
  - `scripts/server_requirements_pin.txt` -- pins `torch`/`transformers`/`accelerate` to
    Kaggle's exact versions (found via a new one-off `scripts/kaggle/version_check/` kernel),
    after a fresh `pip install -e .` on the new server floated to much newer, buggy releases.
- **6 real bugs found and fixed this session, all only surfacing at real training scale**
  (every smoke test was too small to trigger any of them) -- full detail in
  `results/README.md`'s `train_3seed.json` row and `handoff/TASKS.md`'s T9 row, summarized:
  1. `torch==2.14`'s new Triton-JIT op registry crashed `generate()` (missing `Python.h`, no
     sudo to install it) -- fixed by pinning to Kaggle's `torch==2.10`, not by forcing eager
     attention (tried that first, wasn't the actual cause, reverted).
  2. `transformers==5.17` silently dropped `encoder`/`decoder.embed_tokens` weights on
     checkpoint reload -- also fixed by the version pin.
  3. `transformers==5.0.0`'s slow (non-Rust) tokenizer decode path rebuilds its full
     added-tokens dict on every call -- real eval passes took 20+ minutes; fixed by caching
     `tokenizer.all_special_ids` once. This bug was **already present on Kaggle the whole
     time** (explains `bbj`'s suspiciously slow ~32min Kaggle eval passes) -- the server
     didn't cause it, just made it impossible to ignore.
  4. `Seq2SeqTrainingArguments` never set `generation_max_length`, so T9's own CER-based
     checkpoint selection was silently choosing checkpoints based on ~21-byte-truncated
     generations -- `fon` scored DER 1.0 under this bug. **Also already present on Kaggle**
     -- `bbj`'s original good Kaggle number likely survived only because its targets are
     short enough to mostly fit in 21 bytes by luck, not because the selection was sound.
  5. `fp16` -> `bf16` on GPUs that support it (a real fix for real NaN losses seen in every
     run's log until this point -- A100 supports it, Kaggle's T4 doesn't, so this was never
     a live option before).
  6. `compute_metrics` sanitized Trainer's `-100` cross-batch padding sentinel for labels but
     never for predictions -- crashed every seed 100% reproducibly on `fon`'s real
     1227-example eval set (`ValueError: chr() arg not in range`, found via a full traceback
     after adding traceback capture -- two earlier guesses, attention backend and fp16 NaN,
     were both wrong).
- **Real results validated**: `fon` DER mean **0.330 ± 0.004** (first-ever clean 3-seed
  result -- both Kaggle attempts hit OOM), `bbj` DER mean **0.389 ± 0.003** (closely
  reproduces the original Kaggle number, 0.390 -- confirms that result was real, not a
  fluke, despite bugs 3/4 above being silently present in it too). Committed to
  `results/train_3seed.json`.
- Explored Kaggle's T4x2 dual-GPU option (before the server access existed) -- confirmed via
  the Kaggle SDK's own source and a matching open GitHub issue that it's not available
  through the push API, only the web notebook editor UI manually. Abandoned; moot now that
  the GPU server exists.
- A real mistake made and owned this session: tested an invalid `--accelerator` CLI flag
  directly against the live Kaggle kernel slug (should have used a throwaway target),
  accidentally launching a real, unrestricted all-5-languages run that had to be caught and
  stopped via the Kaggle web UI. Contributed to the GPU-quota exhaustion that blocked T9
  before the server access arrived. Lesson: never test against a live production kernel/job.

**What's next, in order:**
1. ~~Wait for `ibo,wol,yor` to finish~~ **done** -- merged into `results/train_3seed.json`.
2. ~~Run T14~~ **done** -- `results/train_ext_t14.json`, DER 1.0 -> 0.634.
3. Promote `feature/t9-server-training` toward `development` -- it currently holds all the
   server scripts, the bug fixes in `src/afrinorm/models/byt5.py`, and the `fon`/`bbj`
   results. Needs a code-review pass (none done yet on this branch) before merging -- the
   user hasn't been asked yet whether to do this now or after T14/T13 also land on it.
4. **T13 (Bambara/Twi data source) is still blocked** on the user's own decision about
   Bamádába's licensing -- untouched this session, still sitting in
   `../afrinorm-worktrees/codex-t11-bam-twi-better-data-source`, not merged.
5. Baselines (T8a, BiLSTM-CRF) currently only cover `ibo`/`yor` -- extending to the other 3
   AfriADR languages is a real, still-open gap if the paper wants that baseline complete.
6. Not GPU work: Phase 3 (HF model/dataset cards, FastAPI demo), complexity profiling (Cohen
   et al. framework), presentation deck rewrite -- all still pending, unrelated to the above.

**Open decisions / things to know:**
- The user asked directly how this project makes it easy for someone else to add a new
  language -- answered in this session's chat, worth capturing here since it's a real design
  question, not just an in-the-moment explanation: the training/eval pipeline itself doesn't
  need to change (proven twice now -- AfriADR and MAFAND-MT both plugged in via the same
  `load_split(lang, split)` shape, byte-level ByT5 needs no vocabulary/tokenizer work for a
  new script or diacritic set, `afrinorm.eval.metrics` is fully generic NFD-decomposition
  based). The real, honest bottleneck for a new language is **data availability**, not code --
  specifically, whether a real corpus exists where the diacritized side is actually,
  consistently diacritized in practice (T13's `fraction_with_diacritics` audit, born from the
  bam/twi/MAFAND-MT failure, is the reusable tool for checking this *before* committing
  training compute, not after).
- Server access details: `kla-ac-gpu-02`, user's own account (`atwiine.mugume`), no sudo, no
  scheduler, `~/afrinorm-venv` (Python 3.12, ~9.4GB), repo cloned at `~/afrinorm` via a
  read-only deploy key added to `atwine/afrinorm` (title: "kla-ac-gpu-02 (GPU training
  server, read-only)"). GPU 0 is shared with another service (a vLLM engine, ~61.6GB
  reserved, not ours) -- always use `CUDA_VISIBLE_DEVICES=1` to target GPU 1, which is this
  project's own.
- Disk usage checked and confirmed a non-issue: `server_runs/` stays at 0 bytes between runs
  (per-seed checkpoints deleted immediately after scoring, by design), 293GB free on the
  server as of this session.

---

## 2026-09-09 (20) — Claude (Claude Code) — T9 3-seed reruns: bbj done, fon blocked on quota, resume 2026-09-12

**Branch:** `development` (one small fix commit); T9's actual work is Kaggle kernel runs, not
local branch work.

**Where things stand, in one line:** `bbj`'s 3-seed run is DONE with real numbers, but sitting
in an unsaved scratch folder, not committed. `fon` is NOT done — two failed attempts, a real
fix is committed on `development` (not yet promoted), and the weekly Kaggle GPU quota is
exhausted until **2026-09-12** (`quotaRefreshTime` from `kaggle.api.quota_view()`). Nothing is
currently running or needs checking before then.

**What changed:**
- **`bbj` (T9, 3 seeds, batch 8, 5 epochs each) completed cleanly on Kaggle** — real numbers,
  no errors: CER mean 0.134 (±0.002), DER mean 0.390 (±0.016), diacritic F1 mean 0.593
  (±0.002), skeleton_violation_rate 0.0 across all 3 seeds. The low std devs across seeds 42/
  43/44 are the actual point of T9 — confirms `bbj`'s reported performance is stable, not a
  lucky/unlucky single run. **This result is only in
  `C:\Users\ic\OneDrive\Desktop\kaggle_bbj_results\train_3seed_results.json` (outside the
  repo) — it has NOT been copied into `results/` or committed anywhere.** That's the first
  thing to do when GPU work resumes, independent of quota (this step needs no GPU).
- **`fon` failed twice:**
  1. First attempt (batch 8, matching `bbj`'s settings): all 3 seeds hit CUDA OOM immediately
     (`fon` has more train examples than `bbj` — 2,637 vs 2,232 — enough to tip it over the
     memory ceiling). Same failure class as T10's twi/bam OOM earlier this project.
  2. Applied the known fix (`TRAIN_BATCH_SIZE`/`EVAL_BATCH_SIZE` 8→4), committed to
     `development` as `421608b`, code-reviewed clean (trivial constant change, low effort, 0
     findings). Re-pushed `fon` at batch 4 — this run got auto-cancelled by Kaggle
     (`KernelWorkerStatus.CANCEL_ACKNOWLEDGED`) partway through, not by either of us. Checked
     `kaggle.api.quota_view()` directly: weekly GPU quota (21,600s / 6h) was already ~70% used
     (15,142s) before this run even had a chance to finish — refreshes 2026-09-12.
  **The batch-size fix itself is real and still believed correct** (unverified end-to-end only
  because quota ran out mid-run, not because the fix failed) — just re-push `fon` once quota
  resets, no further code change expected to be needed.
- **Dual-GPU (Kaggle's "T4 x2") investigated and found not automatable**: confirmed via the
  Kaggle Python SDK's own generated types (`kagglesdk/kernels/types/kernels_api_service.py`)
  that `machine_shape` only documents 3 supported values — `NvidiaTeslaT4`, `NvidiaTeslaP100`,
  `Tpu1VmV38` — no x2 option, and a still-open, unanswered GitHub issue
  (Kaggle/kaggle-api#821) confirms this is a known API gap, not a doc gap. T4x2 is only
  selectable by hand in the Kaggle web notebook editor's dropdown, which breaks the
  edit-script→push→poll automation this project relies on. Abandoned per the user's own call
  ("this will take us a lot of time, lets continue with the previous plan") rather than chase
  a manual-per-run workaround.
- **A real mistake made and owned this session**: while testing what error an invalid
  `--accelerator` CLI flag would produce, ran that test directly against the **live production
  kernel slug** instead of a throwaway one — this silently pushed a real run (all 5 languages
  × 3 seeds, the full unrestricted default) because the language-subset override hadn't been
  set yet at that point. Cost real GPU quota before being caught and stopped (with the user's
  help via the Kaggle web UI's Stop button — the API has no clean single-kernel cancel). This
  likely contributed materially to the quota exhaustion that then blocked the legitimate `fon`
  retry. **Lesson for next time: never run a throwaway/exploratory test against the live
  kernel slug — Kaggle's script-kernel API has no dry-run or staging kernel concept, so any
  push against `atwine/afrinorm-train-3seed` is a real run.**

**What's next, in order, once quota resets 2026-09-12:**
1. Copy `bbj`'s real results from the scratch folder into `results/train_3seed.json` (or
   equivalent) and commit — no GPU/quota needed, doable immediately even before the 12th.
2. Re-push `fon` (3 seeds, batch 4 — `LANGUAGES_TO_TRAIN` override to `["fon"]`, same
   edit-push-revert pattern used throughout T9). Expect ~10-11h wall-clock based on `bbj`'s
   timing (each seed's train+eval+inference cycle ran ~3h).
3. Then `ibo`, `wol`, `yor` — same pattern, one push per language. All at batch 4 now (the
   `TRAIN_BATCH_SIZE=4` commit applies project-wide going forward, not just `fon` — cheap
   insurance against the same OOM recurring, at the cost of roughly 2x more optimizer steps
   per run).
4. Watch the weekly quota (`kaggle.api.quota_view()`) proactively this time — 6h/week is
   tight relative to how long even one language's 3-seed run takes (~10h+), meaning **a
   single language will likely span 2+ weekly quota windows**. Budget accordingly rather than
   assuming a language finishes in one sitting.
5. Once all 5 languages are in: aggregate, write up (mirroring `PHASE1_TRAINING_RESULTS.md`'s
   existing style), then the pending `development`→`staging` push (item below).

**Open decisions / things to know:**
- **The `fon` OOM fix (`421608b`) is on `development`, one commit ahead of `staging`, already
  reviewed clean, waiting on the user's go-ahead to promote** — nothing blocks this except
  asking; it doesn't need to wait for `fon`'s retry to actually succeed.
- **T13 (Bambara/Twi better data source) is still on hold**, per the user's explicit "hold off
  on Bamádába for now" instruction from earlier this week — Codex's `bamadaba.py`,
  `bam.yaml`, and test changes exist only in worktree
  `../afrinorm-worktrees/codex-t11-bam-twi-better-data-source` (branch
  `agent/codex/t11-bam-twi-better-data-source`), NOT merged anywhere. Blocker: Bamádába
  (github.com/maslinych/bamadaba) has no stated open license. Do not merge until the user
  explicitly resolves this. Twi separately still has no usable data source candidate found at
  all (unrelated to the licensing question).
- `main`/`staging`/`origin` are otherwise all in sync as of this entry — the batch-size fix is
  the only outstanding local change anywhere in the repo.
- Scratch folders `C:\Users\ic\OneDrive\Desktop\kaggle_bbj_results\` and
  `...\kaggle_fon_results\` (both outside the repo) hold the raw pulled JSON/log for this
  session's two Kaggle runs — `bbj`'s is real data worth keeping (see item 1 above); `fon`'s
  is just the OOM error dump, safe to delete once the retry succeeds.

---

## 2026-09-04 (19) — Claude (Claude Code) — merged to development, second review, promoting to staging

**Branch:** `development` (this entry documents the promotion itself, not a feature branch).

**What changed:**
- PR #2 (`feature/phase1-full-training` → `development`) merged with the user's explicit
  go-ahead — everything from entry (18) landed on `development`.
- Per the user's ask for "a code review" before `development` → `staging`, ran a second,
  independent review pass — this time scoped to the full `staging..development` diff (42
  commits), not just the feature branch's own diff, since `development` was already ahead of
  `staging` by ~11 older commits (Kaggle GPU infra, presentation deck, README plug-in guide)
  that predated the feature branch and had never been reviewed. 8 finder angles at medium
  effort, 8 findings survived verification, 1 candidate (a suspected checkpoint-selection bug
  in `scripts/kaggle/rescore/rescore.py`) was REFUTED by checking its `kernel-metadata.json`
  directly — confirmed only one `kernel_source` is attached there, so no ambiguity exists
  (unlike `rescore_no_ngram.py`, which genuinely had 3 sources and needed the entry-(18) fix).
- All 8 findings fixed in PR #3 (`fix/pre-staging-review-findings` → `development`), merged
  with the user's go-ahead. Most severe: `scripts/kaggle/train/train_all.py` was hardcoded to
  only train `wol`/`yor` despite its own banner claiming "all 5 AfriADR languages" — a
  leftover from a disk-space recovery run, restored to all 5 as the default (nothing already
  reported was affected — those numbers came from the dedicated `*_fix` scripts, not this
  one). Also fixed: `run_kernel.py` exiting 0 on a genuine kernel error, a self-contradicting
  improvement table in `train_smoke.py` (`der` says worse, `diacritic_recall` — its exact
  mirror — said better for the same run), `train_smoke.py`'s `no_repeat_ngram_size=3` pin
  directly contradicting the guidance later written into `generate_predictions`' own
  docstring (removed), an undisclosed Unicode-normalization confound in the `yor`/`fon`/`ibo`
  fix scripts' hardcoded baselines (documented, not retrained — bbj's measured effect size
  suggests real impact is small), a missing explicit `model.eval()` in `generate_predictions`,
  a redundant double-normalization pass in `evaluate_all`'s CER/WER path, and documented (not
  centralized) why the Kaggle dataset-bootstrap boilerplate is duplicated across 9 scripts —
  confirmed via a web search that Kaggle `script`-type kernels can't import sibling files, so
  real centralization needs a separate utility-script kernel, which wasn't attempted given the
  risk of breaking production kernels without being able to test it live cheaply.
- 54 tests pass, `ruff` clean at every step.
- **Mistake made and owned this session**: while checking on the `rescore_no_ngram` kernel's
  status (entry (18)'s rescore confirmation work), accidentally re-invoked the push-and-poll
  wrapper (`run_kernel.py`) instead of polling status directly, which restarted an
  already-~2-hour-in-progress kernel run from scratch. It re-ran cleanly with identical
  results, so nothing is factually wrong, but it cost real GPU quota. Flagged directly to the
  user at the time.

**What's next:**
1. Promote `development` → `staging` directly (per `CONTRIBUTING.md`, `staging` isn't a PR
   target) with the user's explicit go-ahead — this is the very next action, already confirmed
   `main == staging` beforehand so this closes the entire gap in one step.
2. The user floated possibly going straight to `main` too but settled on stopping at
   `staging` for now ("we shall keep everything at the staging branch... until we have done a
   couple more things") — treat `main` as a separate future decision requiring its own PR,
   explicit merge approval, and a second independent review via `open-code-review-delegate`
   per the user's standing global rules. Don't assume it without asking again.
3. Everything from entry (17)'s items 2-4 (presentation deck rewrite, `bbj`/`ibo` analysis,
   baselines, complexity profiling, `wol` at `max_length=512`) is still pending and unrelated
   to the promotion work.
4. At the user's request, README badges (Python/PyTorch/Transformers/ByT5/license/ruff) and
   10 GitHub repo topics were added in entry (18) for discoverability — already done, no
   further action needed there.

**Open decisions / things to know:**
- Two local git branches from this session (`feature/phase1-full-training`,
  `fix/pre-staging-review-findings`) are merged and pushed to `origin` but not deleted —
  routine cleanup, not urgent.

---

## 2026-09-04 (18) — Claude (Claude Code) — code review fixed, rescore confirmed, branch ready to promote

**Branch:** `feature/phase1-full-training` (off `development`, still not yet pushed to origin
or opened as a PR as of this entry).

**What changed:**
- Ran the code-review skill against the full `development..feature/phase1-full-training`
  diff (entry (17)'s item 1) — 10 findings, all fixed in one commit. Most severe:
  `scripts/kaggle/rescore_no_ngram/`'s checkpoint selection picked whichever attached kernel
  source mounted `<lang>/final` first, with no ordering guarantee — could have silently
  scored a stale checkpoint under the wrong `max_length`. Also fixed: CER/WER not
  NFC-normalizing before scoring (unlike DER/WDER's internal NFD handling), WDER
  undercounting a spurious diacritic in an already-bearing word, 5-6x duplicated
  checkpoint-cleanup/truncation-rate logic (now centralized in
  `afrinorm.models.byt5.cleanup_intermediate_checkpoints` and
  `afrinorm.eval.metrics.compute_truncation_rate`), `no_repeat_ngram_size` not pinned in
  scripts whose before/after comparisons depended on the library default, unbatched
  tokenization in `scripts/inspect_data_quality.py`. 54 tests pass (8 new), `ruff` clean.
- **Re-ran `rescore_no_ngram` after the checkpoint-selection fix**, to check whether the bug
  had actually mattered for the `wol`/`yor`/`fon` numbers already reported in entry (17). It
  hadn't — the rerun returned DER 0.1497/0.0960/0.3270, matching the already-reported
  0.150/0.096/0.327 exactly. **The final ranking in `PHASE1_TRAINING_RESULTS.md` stands
  unchanged**; the fix only guarantees correctness on any future rerun with multiple
  checkpoint sources attached. Noted directly in `PHASE1_TRAINING_RESULTS.md` and
  `CHANGELOG.md`.
- **Mistake worth flagging**: while checking on the above kernel's status, accidentally
  re-invoked `run_kernel.py` (which unconditionally re-pushes before polling) instead of
  polling status directly — this killed and restarted an already ~2-hour-in-progress run
  from scratch. It re-ran cleanly and gave the same numbers, so nothing is factually wrong,
  but it cost real GPU quota. Lesson: once a kernel is confirmed pushed and running, poll
  `kaggle kernels status` directly — never re-invoke the push-and-poll wrapper mid-run.
- Added README badges (Python, PyTorch, Transformers, ByT5, Apache-2.0, ruff) and 10 GitHub
  repo topics (`python`, `pytorch`, `nlp`, `huggingface`, `byt5`, `machine-learning`,
  `diacritics`, `low-resource-languages`, `african-languages`, `seq2seq`) at the user's
  request, ahead of promoting this branch.

**What's next — per the user's explicit direction this session:**
1. Push `feature/phase1-full-training` to `origin`, open a PR against `development` (this
   repo's `CONTRIBUTING.md`: PRs target `development`; `staging`/`main` are promotion
   targets, not direct PR targets). Merge only after the user's explicit go-ahead — an open
   PR is not itself permission to merge.
2. After merge: `development` will be ahead of `staging` by both this branch's ~29 commits
   *and* a handful of older commits already in `development` but never promoted (README
   plug-in guide/CONTRIBUTING.md/GitHub templates, the presentation deck, the Phase 1 ByT5
   pipeline groundwork) — confirmed via `git log staging..development`. Those older commits
   have NOT been through this session's code-review pass and should get one before the
   `development` → `staging` promotion, per the user's explicit ask for "a code review" at
   that step.
3. Promote `development` → `staging` directly (no PR; `staging` isn't a PR target per
   `CONTRIBUTING.md`) only after that review and with the user's explicit go-ahead — confirmed
   `main == staging` currently (`git log main..staging` is empty), so this step is the whole
   gap.
4. The user floated possibly going all the way to `main` too ("because it has been a lot of
   work") but then settled on "we shall keep everything at the staging branch" for now — read
   as: stop at `staging`, `main` is a separate future decision requiring its own PR, explicit
   merge approval, and (per the user's standing global rules) a second independent review via
   the `open-code-review-delegate` skill right before that PR goes up. Don't assume it without
   asking again.
5. Everything from entry (17)'s items 2-4 (presentation deck rewrite, `bbj`/`ibo` analysis,
   baselines, complexity profiling, `wol` at `max_length=512`) is still pending and unrelated
   to the promotion work above.

**Open decisions / things to know:**
- `scripts/kaggle/rescore_no_ngram/output/` (small JSON/log) was pulled and read, then left
  in place — it's gitignored (`scripts/kaggle/*/output/`), no cleanup needed.

---

## 2026-09-04 (17) — Claude (Claude Code) — bbj settled: all 5 languages on final numbers

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- Re-pushed the code dataset (was stale — the Unicode normalization fix from entry (15) had
  never actually been pushed before entry (16)'s `ibo`/`bbj` run launched, confirmed by
  checking rather than assuming).
- `scripts/kaggle/train_bbj_fix2/` completed: `bbj` retrained a second time with NFC
  normalization included, isolating its effect from the C1 fix already applied. Script
  includes a sanity check that fails fast if `normalize_unicode` isn't present in the
  installed package, so a stale push can't silently waste the run again — confirmed passing
  in the live log before trusting the rest.
- **Result: DER 0.391 → 0.386, CER 0.117 → 0.115 — a half-point move, not the large jump the
  89.5%-affected-rows finding suggested.** The hypothesis that Unicode encoding was `bbj`'s
  real bottleneck was tested directly and didn't hold up. `bbj` remains the clear
  weakest-performing language of the five (still ahead of only itself, essentially) — most
  likely explained by its training set being the smallest of all five (2,232 examples)
  combined with genuine tonal/diacritic complexity for Ghomálá', neither yet confirmed.
- First real-model demonstration of the new diacritic precision/recall/F1 metrics (entry 15)
  on an actual training run: `bbj`'s result is precision 0.622 / recall 0.614 / F1 0.618.
- **All 5 languages are now on final, corrected numbers.** Final ranking, best to worst DER:
  `ibo` (0.060) < `yor` (0.096) < `wol` (0.150) < `fon` (0.327) < `bbj` (0.386). The
  retraining/rescoring phase of the C1 investigation that started in entry (14) is complete.
- Updated `PHASE1_TRAINING_RESULTS.md` (rewrote the leading section with the final 3-way
  comparison and final ranking table), `README.md`, `CHANGELOG.md`, and `docs/design.html`
  (Phase 1.5 status badge, the Phase 0 Unicode-normalization suggestion box, the top callout).

**What's next — per the user's explicit request, in this order:**
1. **The code review** of this branch's accumulated work (entries 8-17) — the user asked for
   this to happen once `bbj` settled, specifically "so we don't have so much to review."
   `bbj` has now settled. This is the very next thing to do.
2. Rewrite the presentation decks (`docs/PRESENTATION.md` / `docs/presentation.html`) — safe
   to do now that the numbers are final rather than a moving target; still not touched.
3. `bbj`'s real bottleneck, `ibo`'s surprising strength, and the case-artifact/data-volume
   conclusions all need real analysis against final numbers — see
   `PHASE1_TRAINING_RESULTS.md`'s "what this means going forward" for the full list.
4. Baselines, complexity profiling, `wol` at `max_length=512` — all still pending.
5. Eventually: present this branch to the user for a merge-to-`development` decision — a lot
   of real work has accumulated on it since the last promotion past `development`.

**Open decisions / things to know:**
- A note on process, from a conversation with the user this session, worth keeping for future
  work on this project: the distinction between a **bug** (wrong numbers — worth stopping to
  fix, like C1) and a **limitation** (known, documented, unsolved — normal for a paper's
  Limitations section, not something that has to be solved first) is the operating rule now.
  The Unicode normalization retrain was justified under "plausible bug"; having tested it and
  found it wasn't the explanation, `bbj`'s remaining gap is now correctly a limitation to
  investigate via the complexity-profiling pass, not another retrain to chase blindly.
- Downloaded output (`scripts/kaggle/train_bbj_fix2/output/`) is small JSON/log/config only —
  clean up after use, same as every previous entry.

---

## 2026-09-04 (16) — Claude (Claude Code) — ibo/bbj retrain landed: ibo is now the best language

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- `scripts/kaggle/train_ibo_bbj_fix/` (launched in entry (14), NFC fix from entry (15) did
  NOT make it into this run — see the timing-gap note in that entry) completed cleanly, no
  errors for either language.
- **`ibo`: DER 0.74 → 0.060** (92% relative reduction), CER 0.439 → 0.015 (beats its own
  no-op baseline of 0.098 for the first time on this language), 0% truncation,
  `skeleton_violation_rate` 0.13%. **`ibo` is now the single best-performing language in the
  whole project** — better than `yor` (0.096) and `wol` (0.150). Complete reversal from every
  earlier ranking, where `ibo` was solidly mid-tier.
- **`bbj`: DER 0.77 → 0.391** (49% relative reduction) — real, from the C1 fix alone, but
  **not final**: this run predates the Unicode normalization fix (89.5% of `bbj`'s data
  affected). `bbj` is now the clear worst performer of the five, worse than `fon`.
- Corrected ranking, best to worst DER: `ibo` (0.060) < `yor` (0.096) < `wol` (0.150) <
  `fon` (0.327) < `bbj` (0.391, provisional).
- Updated `PHASE1_TRAINING_RESULTS.md` (the leading "decisive fix" section now covers all 5
  languages), `README.md`, `CHANGELOG.md`, and `docs/design.html`'s Phase 1.5 (marked done,
  `bbj` retrain-with-normalization now the explicit new top item).
- Presentation decks still deliberately not touched — same reasoning as entry (14), now
  doubly true: the story has changed twice since they were last accurate, a full rewrite is
  needed once `bbj`'s corrected number lands, not a third patch.
- User asked a good process question mid-session: worried that a code-review pass (planned
  once `bbj` settles) might keep surfacing things that "require another retrain," making the
  work never-ending. Landed on a real distinction worth keeping: a **bug** (wrong numbers,
  like C1) is worth stopping for; a **limitation** (known, documented, unsolved — e.g. no
  baselines yet, `ibo`'s test-set leakage) is normal and belongs in a paper's Limitations
  section, not something that has to be fixed before merging or publishing. The code review
  is scoped to software quality on the diff, not a re-audit of scientific validity — the audit
  already did that pass. Any review finding that would need a retrain goes on this backlog by
  default, not auto-triggers another cycle.

**What's next:**
1. **Retrain `bbj` once more** with Unicode normalization now included — the one remaining
   language before all 5 are on fully corrected numbers. This was explicitly agreed as worth
   doing (a plausible bug, not just a limitation) before the code review happens.
2. **Then: the code review** the user asked to do once `bbj` settles — scoped to the diff's
   software quality (correctness, simplification, efficiency), not a re-run of the audit.
3. Re-run `wol` at `max_length=512` for consistency with the other four (still open, low
   urgency — `wol`'s own truncation is already small at 1.8%).
4. Revisit the case-artifact/data-volume conclusions now that 4 of 5 languages have real
   numbers — `ibo` overtaking everyone is itself worth explaining, not just noting.
5. Baselines, complexity profiling, presentation deck rewrite — all still pending, per
   `PHASE1_TRAINING_RESULTS.md`'s own "what this means going forward" list.

**Open decisions / things to know:**
- This branch (`feature/phase1-full-training`) has substantial unreviewed work accumulated.
  User explicitly wants the code review held until after the `bbj` retrain lands, specifically
  so it doesn't accumulate even more first — asked to be reminded once `bbj` settles, which is
  now the very next step (item 1 above), immediately followed by the review (item 2).

---

## 2026-09-04 (15) — Claude (Claude Code) — Phase 0 no-GPU work while ibo/bbj trains

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:** three no-GPU Phase 0 items from the audit, done while entry (14)'s
`ibo`/`bbj` retrain ran on Kaggle (user explicitly asked what could be done in the meantime):

1. **Data QA pass** (`scripts/inspect_data_quality.py` / `DATA_QA.md`, finding m3): `wol` has
   a *second* outlier beyond the one the audit found, this one in the **test** split (1,310
   tokens); `ibo` has **163 cross-split duplicate pairs** (same sentence in train AND
   test/validation) — a real leakage risk in AfriADR's own published splits. `yor` has 1;
   `bbj`/`fon` clean. Reports only, nothing excluded automatically.
2. **Diacritic precision/recall/F1** (`src/afrinorm/eval/metrics.py`, finding C3): closes the
   DER false-positive blind spot. Recall defined as exactly `1 - DER` by construction (can't
   drift apart). `evaluate_all` now returns 10 metrics. `VALIDATION.md` regenerated — the
   no-op baseline visibly shows precision=1.0/recall=0.0 for every language, a live
   demonstration of "read them together." 5 new tests.
3. **Unicode normalization** (`src/afrinorm/data/afriadr.py`, finding M4) — **the big one**.
   Added `normalize_unicode` (NFC), applied to both columns in `load_split`. Measured against
   real data before assuming impact: **`bbj` had 89.5% of rows (4,294/4,795) stored in
   decomposed NFD form**, all changed by this fix; `fon` 6.9%; `ibo`/`wol`/`yor` already fully
   NFC. `bbj` has been the weakest language in every Phase 1 result so far — this is a
   plausible real contributor, not cleanup. 3 new tests, 43 total passing.

**Critical timing gap — read this before trusting `bbj`'s numbers from entry (14)'s run:**
the Unicode normalization fix (item 3) was pushed to the Kaggle code dataset *after*
`atwine/afrinorm-train-ibo-bbj-fix` was already launched and running. That in-flight run does
**not** include NFC normalization. Its `bbj` results, whatever they turn out to be, are not
the final word on `bbj` — a follow-up `bbj`-only retrain with normalization included is
needed regardless of how the current run's `bbj` numbers look.

**What's next:**
1. Wait for `atwine/afrinorm-train-ibo-bbj-fix` to complete (entry (14)'s run); pull results.
2. **Retrain `bbj` again**, this time with Unicode normalization included — do not treat the
   current run's `bbj` numbers as final. `ibo`'s numbers from the current run ARE final
   (unaffected by the normalization fix — 0% of its rows changed).
3. Consider whether `fon` also needs a normalization-only re-check (6.9% of rows affected —
   probably not worth a full retrain on its own, but worth noting if `fon`'s numbers still
   look off after the C1 fix already applied).
4. Everything else in Phase 1.5 (skeleton-preserving projection, baselines, multi-seed
   reporting) still stands.

**Open decisions / things to know:**
- `ibo`'s cross-split leakage (163 pairs, finding above) means some of its test performance
  may reflect memorization rather than generalization — worth caveating whenever `ibo`'s
  numbers are reported, independent of the C1/normalization fixes.
- The code dataset (`atwine/afrinorm-code`) has been re-pushed multiple times this session
  (after the `no_repeat_ngram_size` default change, and implicitly needs another push before
  any new kernel picks up the Unicode normalization fix — check `push_code_dataset.py` was
  run before launching the next training kernel).

---

## 2026-09-04 (14) — Claude (Claude Code) — C1 confirmed: the decoding constraint was suppressing everything

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- Ran `scripts/kaggle/rescore_no_ngram/` (inference-only, no retraining): reloaded the current
  checkpoints for `wol`, `yor`, `fon` and regenerated with `no_repeat_ngram_size=0` instead of
  3 (the byte-level constraint the project audit flagged as finding C1). **The result is the
  single biggest finding in this project so far.** Every metric, every language, improved
  sharply:
  - DER: `wol` 0.336→0.150, `yor` 0.526→0.096, `fon` 0.744→0.327 (55-82% relative reduction).
  - CER: `wol` 0.185→0.077, `yor` 0.331→0.054, `fon` 0.564→0.115.
  - Truncation: `wol` 4.6%→1.8%, `yor` 3.3%→0.0%, `fon` 50.1%→0.4% (essentially eliminated).
  - `skeleton_violation_rate`: 90-97% → under 10% for all three — the case-artifact
    investigation from entries (9)-(10) was measuring skeleton violations mostly caused by
    this decoding bug, not case differences or "real model mistakes" as concluded at the time.
  - `yor`'s new DER (0.096) is now better than `wol`'s old headline number (0.336). The model
    was working far better than any number reported so far suggested.
- **Fixed in code, not just documented**: `generate_predictions`'s default
  `no_repeat_ngram_size` changed 3 → 0 in `src/afrinorm/models/byt5.py`, with the full
  reasoning in the docstring. Ran the existing test suite and lint after the change — clean.
- `ibo` and `bbj` could NOT be included — their checkpoints no longer exist (overwritten by
  the `wol`/`yor` recovery run in entry (8), before either could be rescored the way
  `wol`/`yor`/`fon` were here). This is now the clear next step, not one option among several.
- Updated `PHASE1_TRAINING_RESULTS.md` with a new top section ("The decisive fix") that
  supersedes most of the document's earlier narrative — left the original investigation trail
  intact below it (marked historical) since it's a real record of how the finding was reached,
  including the corrections along the way. Updated `CHANGELOG.md`, `README.md`, and
  `docs/design.html`'s Phase 1.5 (marked the rescoring item done, added the `ibo`/`bbj`
  retrain as the new top item) to match.
- Did not update the presentation decks this round — they're getting stale relative to
  `PHASE1_TRAINING_RESULTS.md` now (still show the old, suppressed `wol`/`yor`/`fon` numbers)
  and need a real pass, not a quick patch, given how much the story has changed.

**What's next:**
1. **Retrain `ibo` and `bbj` from scratch** with the corrected default — the clear top
   priority. Until this lands, 2 of 5 languages are still reporting suppressed numbers.
2. Consider re-running `wol` at `max_length=512` too, for consistency and to check whether its
   small residual truncation (1.8%) closes further.
3. Revisit the case-artifact conclusions from entries (9)-(10) — they were measured against
   DER numbers now known to be artificially inflated by this bug, and may not hold at the
   much lower error rates the fix reveals.
4. Update the presentation decks (`docs/PRESENTATION.md` / `docs/presentation.html`) once all
   5 languages are on the corrected numbers — a full pass, not a patch, given the scale of
   the change.
5. Everything else in Phase 1.5 (metrics precision/recall, skeleton-preserving projection,
   baselines, multi-seed reporting) still stands, roughly in the order `docs/design.html`
   lists them.

**Open decisions / things to know:**
- The `no_repeat_ngram_size=3` default existed for a real reason (an undertrained smoke-test
  model looping) — if a future undertrained checkpoint reproduces that failure mode, the fix
  is to fix the training run, not to re-enable this constraint at the byte level. Noted in the
  `generate_predictions` docstring.
- Downloaded output (`scripts/kaggle/rescore_no_ngram/output/`) is small JSON/log only —
  clean up after use, same as every previous entry.

---

## 2026-09-03 (13) — Claude (Claude Code) — fon fix attempted: same symptom, different cause

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- `scripts/kaggle/train_fon_fix/` (launched in entry (12) below) completed. Retrained `fon`
  at `max_length=512`, same procedure that fixed `yor`. **It didn't work**: truncated outputs
  stayed at 50.1% (791/1,579), barely down from whatever the untracked original rate was; DER
  0.77 → 0.744, CER 0.606 → 0.564 (still far worse than the 0.173 no-op baseline). Sample
  predictions show generation stopping mid-sentence well short of the length cap — not a
  length problem this time.
- This is a real negative result, and a useful one: it weakens "`max_length` was the whole
  story" and strengthens the audit's C1 finding (`docs/proposed-updates.html`) — the
  byte-level `no_repeat_ngram_size=3` constraint possibly forcing early termination when no
  legal continuation exists, independent of how high `max_length` goes. `yor` improved a lot
  under the `max_length` fix but didn't reach zero truncation either (3.3% residual) — now
  read as partial evidence of the same underlying mechanism, not two unrelated bugs.
- Updated `PHASE1_TRAINING_RESULTS.md` (new "why it didn't work" section, mirroring the `yor`
  fix section), `CHANGELOG.md`, `README.md` with the honest result.
- Did **not** touch `docs/design.html`'s Phase 1.5 action list — the fix it already prescribes
  (rescore with `no_repeat_ngram_size=0`, no retraining) is exactly what this finding argues
  for doing next; no plan change needed, just stronger evidence it's the right next step.

**What's next:**
1. **This is now the clear next action, not one option among several**: rescore the saved
   `wol`/`yor`/`fon` checkpoints (fon's is on `atwine/afrinorm-train-fon-fix`) with
   `no_repeat_ngram_size=0` and a `max_new_tokens` bound instead. Inference only, no
   retraining, ~1 GPU-hour per language. If it resolves `fon`'s truncation where `max_length`
   alone didn't, that's strong confirmation of C1 as the shared root cause.
2. Do not attempt further `max_length` increases for `fon` before the above — the evidence
   points away from length being the bottleneck.
3. Everything else in Phase 1.5 / the "what's next" list in `PHASE1_TRAINING_RESULTS.md` and
   `docs/design.html` still stands unchanged.

**Open decisions / things to know:**
- `bbj` was never checked for the same truncation pattern (only `yor` and `fon` have been
  measured/fixed). Worth a quick truncation-rate check on `bbj`'s existing predictions before
  assuming it's fine, given it also has a smaller training set like `fon`.
- Downloaded output (`scripts/kaggle/train_fon_fix/output/`) is small JSON/log/config only —
  clean up after use, same as every previous entry.

---

## 2026-09-03 (12) — Claude (Claude Code) — audit findings folded into the phased plan

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- Ran a full project audit at the user's request: idea/plan/literature/results, scored
  51/100 for publishability. Two new critical findings not previously known: `generate_predictions`'s
  `no_repeat_ngram_size=3` operates at the byte level and forbids the correct output for
  89-98% of real test references (measured directly); `compute_der` is recall-only and scores
  a hypothesis that over-diacritizes everything as 0.0 error (also measured directly). Full
  writeup: `docs/PROPOSED_UPDATES.md` / `docs/proposed-updates.html`.
- Folded every finding (14 total: C1-C4, M1-M6, m1-m4) into `docs/design.html`'s existing
  phased plan under the specific phase each belongs to, rather than leaving them in a
  separate document — added a new Phase 1.5 ("fix the result layer") between Phase 1 and
  Phase 2, since extending coverage on unvalidated results would multiply the same problems.
  Caught and fixed a first-pass gap where 5 of 14 findings had landed in the general Risks
  section instead of their owning phase, after being asked to verify nothing was left out.
- Launched `scripts/kaggle/train_fon_fix/` to test whether `fon` has the same `max_length`
  truncation issue `yor` had (confirmed at commit time: 18.1% of `fon` targets exceed the old
  256-token cap, independently re-verified locally before committing to the fix).

**What's next:** see entry (13) above — the `fon` run this entry launched has already
completed and produced a real finding.

**Open decisions / things to know:** none new beyond what entry (13) states.

---

## 2026-09-03 (11) — Claude (Claude Code) — yor truncation fix verified by retraining

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- Sized the fix with real data before touching code: tokenized every language's target
  sentences with the actual ByT5 tokenizer. `yor` had 24.2% of targets over the old 256-token
  cap (p95=393, p99=533), `fon` 18.1% (p99=557); `wol`/`ibo`/`bbj` mostly unaffected. Picked
  512 as the new `DEFAULT_MAX_LENGTH` (`src/afrinorm/models/byt5.py`) -- covers the bulk of
  both distributions without chasing rare long-tail outliers (`yor`'s max is 1,649).
- Re-pushed the code dataset, then retrained **`yor` only** (`scripts/kaggle/train_yor_fix/`)
  -- not all 5, the others don't need it or need it far less. Batch size dropped 8 -> 4 as a
  precaution (doubling sequence length carries similar OOM risk to the batch-size increase
  that failed earlier this session).
- **Fix confirmed, not assumed**: truncated outputs dropped from 52.4% (816/1,558) to 3.3%
  (51/1,558). DER improved 0.684 -> 0.526 (23% relative). CER improved 0.592 -> 0.331 (44%
  relative) -- the first time `yor`'s fine-tuned CER has beaten its own no-op baseline (0.342)
  anywhere in this project.
- **`yor` now outperforms `ibo`** (0.526 vs 0.74 DER) despite similar training data -- this
  actually restores support for the original "more data helps" theory, which looked broken
  only because `yor`'s original number was confounded by the truncation bug, not a clean test
  of the theory.
- `yor` still trails `wol` (0.336) post-fix, and `skeleton_violation_rate` barely moved
  (96.7% -> 96.4%) -- real character-level noise remains in `yor`'s output (stray/duplicated
  combining marks visible in the sample predictions), unrelated to length or case. The
  diacritic-complexity hypothesis (Phase 0: `yor` has the highest no-op CER of all 5) regains
  credibility now that it's not entangled with the length-cap artifact.
- Updated all docs with the confirmed numbers: `PHASE1_TRAINING_RESULTS.md`, `README.md`,
  `CHANGELOG.md`, both presentation decks (HTML republished to the same artifact URL).

**What's next:**
1. `fon` showed a similar (18.1%) affected-token rate in the same measurement but hasn't been
   retrained/verified the way `yor` was -- real candidate for the same fix, not yet done.
2. Train the BiLSTM-CRF and zero-shot-LLM baselines (still not started).
3. Run the Cohen et al. complexity-profiling pass -- more meaningful now that truncation isn't
   masking `yor`'s real complexity signal.
4. This branch (`feature/phase1-full-training`) still hasn't been presented to the user for a
   merge-to-`development` decision -- four commits of real work have landed on it since the
   last time this was raised.

**Open decisions / things to know:**
- `scripts/kaggle/train_yor_fix/output/` (and the rescore/train output dirs from earlier
  entries) are gitignored, small JSON/log pulls -- deleted after use each time, not meant to
  accumulate in the working tree.
- The `yor` checkpoint on Kaggle under `atwine/afrinorm-train-yor-fix`'s own output is now the
  current one to use for `yor` specifically; the one under `atwine/afrinorm-train` (entry 8)
  is the stale, truncation-affected version for that language only -- `wol`/`ibo`/`fon`/`bbj`
  checkpoints under `atwine/afrinorm-train` are still the current ones for those languages.

---

## 2026-09-03 (10) — Claude (Claude Code) — full-corpus confirmation: truncation, not case, is the real yor problem

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- `scripts/kaggle/rescore/` (launched in entry (9)) completed. Confirms the sample-based
  correction with real numbers across the full test sets (1,500 `wol`, 1,558 `yor`):
  - Case-only differences account for **13.6%** of `wol`'s counted diacritic errors and
    **4.2%** of `yor`'s. Ignoring case entirely moves DER by only 8.4% / 3.4% relative. Real,
    small, confirmed — not the top-priority fix entry (8) originally flagged it as.
  - **The actual finding: 52.4% of `yor`'s test predictions (816/1,558) are truncated to
    under 60% of the reference length**, vs. 4.6% (69/1,500) for `wol`. This is not subtle
    and is almost certainly the real reason `yor` underperforms `ibo` despite near-identical
    training data — ahead of both the case artifact and the earlier "diacritic complexity"
    hypothesis (entry (8)), though complexity may still matter once truncation stops masking
    it. Consistent with `max_length=256` bytes in `src/afrinorm/models/byt5.py` being tight
    for `yor` specifically.
- Updated `PHASE1_TRAINING_RESULTS.md`, `README.md`, `CHANGELOG.md`, `docs/PRESENTATION.md`,
  `docs/presentation.html` (republished) with the confirmed percentages, replacing the
  sample-based estimates from entry (9).
- One recurring operational note worth keeping: the local `run_kernel.py` poller's own
  60-minute timeout expired while this kernel was still legitimately running (inference over
  ~3,000 sentences with `no_repeat_ngram_size` greedy decoding took longer than training-run
  timings suggested) — this surfaced to the user as a "failed" background task even though
  the Kaggle-side job was healthy throughout. Recovered by checking `kaggle kernels status`
  directly rather than trusting the local wrapper's exit code, same lesson as the earlier
  session/background-task orphaning incident. Consider a longer default `--timeout-minutes`
  for inference-heavy (not just training) kernels if this recurs.
- Downloaded output (`scripts/kaggle/rescore/output/`, `scripts/kaggle/train/output/`) is
  small JSON/log only, not committed — clean up if left lying around.

**What's next:**
1. Fix `yor`'s truncation — check `yor` reference sentences' actual byte length distribution
   against `max_length=256` first, to size the fix (raise `max_length` for `yor`, or all
   languages) correctly rather than guessing a new number.
2. Re-run `yor` (just that language, not all 5) after the fix and compare before/after.
3. Revisit the Cohen et al. complexity-profiling pass once truncation is fixed — it may reveal
   a real complexity signal that was being masked by truncated outputs.
4. Train the BiLSTM-CRF and zero-shot-LLM baselines (still not started).
5. This branch (`feature/phase1-full-training`) still hasn't been presented to the user for a
   merge-to-`development` decision.

**Open decisions / things to know:**
- None blocking — investigation is closed out for now; next work is the actual truncation fix,
  which is a real code/config change, not another measurement pass.

---

## 2026-09-03 (9) — Claude (Claude Code) — case-artifact hypothesis corrected

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- Entry (8) below flagged the case-inconsistency artifact as "the single highest-leverage
  next investigation" for DER. Actually investigated it now, and the earlier read doesn't
  hold: reused the real production scoring code (`_to_letter_units`, the same
  `SequenceMatcher` alignment `compute_der` uses) to classify every skeleton-violation span
  in the real `wol`/`yor` test predictions as either purely a case difference or a genuine
  divergence. On a 10-sentence sample, case-only spans account for a small minority of the
  diacritic-error positions actually swept into DER (0% for `wol`, ~4% for `yor`) — most of
  the inflation is real model mistakes. A high `skeleton_violation_rate` mostly just means
  "the model made *some* mistake in this sentence," which is true almost always for reasons
  unrelated to case.
- A more concrete, previously-unnoticed lead surfaced from the same predictions: **several
  `yor` outputs are truncated mid-sentence**, well short of the reference. Plausibly
  `max_length=256` (bytes, in `src/afrinorm/models/byt5.py`) is too tight for Yorùbá, whose
  diacritics push UTF-8 byte length up faster per character than the other 4 languages.
  Not yet confirmed as the root cause — flagged as the better next thing to check, ahead of
  the case artifact.
- Corrected the claim everywhere it had been stated: `PHASE1_TRAINING_RESULTS.md`,
  `README.md`, `CHANGELOG.md`, `docs/PRESENTATION.md`, `docs/presentation.html` (republished
  to the same artifact URL).
- Launched `scripts/kaggle/rescore/` — a new, training-free Kaggle kernel that reloads the
  two already-trained checkpoints (via `kernel_sources: ["atwine/afrinorm-train"]`, no
  retraining) and reruns this same case-only vs. real-divergence classification across the
  FULL test sets (1500 `wol`, 1558 `yor`) instead of the 10-sentence sample, plus a
  truncation-rate check. Running as of this entry — pull `rescore_results.json` via
  `run_kernel.py`'s pattern once complete and update the docs above with the real percentage
  in place of the sample-based estimate.
- User raised a real scope question mid-investigation: is this project about the *tool*
  (build a working, honest pipeline — garbage in, garbage out is not our problem) or about
  chasing result accuracy indefinitely? Landed on: the eval harness (`metrics.py`) is our own
  code, not the user's data — miscalibration in it is in-scope to fix (it's the actual Phase 0
  deliverable). Open-ended chasing of *why the model underperforms* (baselines, complexity
  profiling, etc.) is the part that should stay bounded and decided per-topic, not pursued by
  default.

**What's next:**
1. Pull `scripts/kaggle/rescore/` results once the kernel completes; replace the sample-based
   estimate in `PHASE1_TRAINING_RESULTS.md` (and the other docs) with the real full-test-set
   percentage.
2. Investigate the `yor` truncation pattern (`max_length` vs. actual byte-length distribution
   of `yor` references) — now the more promising lead than the case artifact.
3. Train the BiLSTM-CRF and zero-shot-LLM baselines for a real comparison point (still not
   started).
4. Run the Cohen et al. complexity-profiling pass (still not started).

**Open decisions / things to know:**
- `scripts/kaggle/rescore/` may still be running when this is read — check
  `kaggle kernels status atwine/afrinorm-rescore` before assuming it's done.
- This branch (`feature/phase1-full-training`) still hasn't been presented to the user for a
  merge-to-`development` decision — substantial work has landed since Phase 0's promotion to
  `staging`/`main`, none of it promoted past `development` yet.

---

## 2026-09-03 (8) — Claude (Claude Code) — real training complete, results in

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged)

**What changed:**
- The training run noted as in-progress in the entry below completed. Needed a recovery
  run for `wol`/`yor` after the first attempt hit a real disk-space bug (checkpoints never
  cleaned up across languages — see `CHANGELOG.md`), then a second recovery attempt after a
  batch-size increase caused an immediate CUDA OOM. Both fixed for real, not worked around.
- **Real results, all 5 languages**: `wol` is the standout — DER 1.00 → 0.34 (66% relative
  reduction), one test example an exact character-for-character match. `ibo` and `yor` are
  mid-tier (~0.68-0.74). `bbj`/`fon` (smallest datasets) and `yor` (large dataset but highest
  diacritic complexity) show a truncation pattern. Full writeup: `PHASE1_TRAINING_RESULTS.md`.
- **Corrected an earlier conclusion**: after the first 3 languages, the read was "more data
  → better results." That doesn't hold once all 5 are in — `yor` has almost as much data as
  `ibo` but performs like the smallest languages. Diacritic density (Phase 0 already showed
  `yor` has the highest no-op CER of all 5) is a more likely factor. Flagged as an open
  question, not asserted as settled.
- **A real, connecting finding**: confirmed directly that the recurring case-inconsistency
  artifact (seen in every training run so far) registers as a "skeleton violation" in the
  eval harness — a pure case difference alone triggers it, since NFD decomposition treats
  upper/lowercase as different base characters. `skeleton_violation_rate` is 87-97% for every
  language post-training. Per the harness's own documented DER over-penalization limitation,
  this means every DER number in this run is likely somewhat pessimistic — fixing the case
  artifact is now the single highest-leverage next investigation, ahead of anything else.
- User asked two good infrastructure questions mid-run, both answered by checking the actual
  API rather than guessing: (1) why not use Kaggle's 2x-T4 option — checked the kernel-push
  API source directly, confirmed only single T4/P100/TPU are supported, no dual-GPU option
  exists through this pipeline's API. (2) can live progress be monitored — yes,
  `kaggle kernels logs -f <kernel>` streams real running output (`kernels output` returns
  nothing until a run completes); confirmed working live against the actual in-progress run.

**What's next:**
1. Investigate the case-artifact / skeleton-violation connection — a quick diagnostic
   (case-insensitive re-scoring) would show how much it's actually costing every language's
   reported DER before deciding whether to fix it in training or generation.
2. Train the BiLSTM-CRF and zero-shot-LLM baselines for a real comparison point.
3. Run the Cohen et al. complexity-profiling pass — `yor` vs `wol`'s difference here is
   exactly what that framework exists to predict ahead of time.

**Open decisions / things to know:**
- This branch needs a documentation pass (README/CHANGELOG/this log) before it's ready to
  merge — in progress as this entry is being written.
- The preserved `bbj`/`fon`/`ibo` results from the first run
  (`scripts/kaggle/train/first_run_partial_results.json`) and the `wol`/`yor` results from
  the recovery run are both real, both used in `PHASE1_TRAINING_RESULTS.md` — don't treat
  either as stale relative to the other, they're from the same overall Phase 1 attempt.

---

## 2026-09-03 (7) — Claude (Claude Code) — IN PROGRESS, real training running now

**Branch:** `feature/phase1-full-training` (off `development`, not yet merged — code
committed, but results aren't in yet, don't merge until they are)

**What changed:**
- Added `scripts/kaggle/train/` — the real Phase 1 training kernel: full AfriADR
  train/val/test splits (no caps), all 5 languages, 5 epochs each, in one kernel run.
  Built on the exact pattern `train_smoke/` proved: per-language try/except, incremental
  results-writing after each language, checkpoints on Kaggle (not auto-pulled).
- **A real training run is live on Kaggle right now**, launched via `run_kernel.py`
  with a 600-minute local timeout and `--output-file-pattern` so only small text/log/json
  comes back automatically. Estimated several hours (rough math from the smoke test's
  per-step timing: ~4-8 hours for all 5 languages combined).

**If you're picking this up before it finishes:** don't launch a second training kernel
in parallel — check `kaggle kernels status atwine/afrinorm-train` first. If it's still
running, wait for it or check `scripts/kaggle/train/output/train_all_results.json` (if a
prior pull captured it) for whatever's completed so far — results are written after each
language, not just at the end, so partial progress isn't lost even if the kernel times out.

**What's next once results land:** write a PHASE1_TRAINING_RESULTS.md (same rigor as
PHASE1_SMOKE_TEST.md), read the sample predictions before trusting the metrics alone,
then decide whether any language needs more epochs before moving on to the baselines.

---

## 2026-09-03 (6) — Claude (Claude Code)

**Branch:** `feature/phase1-byt5-training` (off `development`, not yet merged)

**What changed:**
- Built the Phase 1 training pipeline: `src/afrinorm/models/byt5.py` (ByT5 fine-tuning via
  HuggingFace `Seq2SeqTrainer`) and `scripts/train_byt5.py` (CLI tying training to the real
  Phase 0 eval harness). 6 new unit tests, deliberately using a tiny randomly-initialized
  model instead of the real 300M-param pretrained weights, so the standard test suite stays
  fast — the real weights are validated for real on Kaggle instead (see below). 35 tests
  total, all passing, `ruff check` clean.
- **Verified end-to-end on live Kaggle GPU hardware, twice** (`scripts/kaggle/train_smoke/`,
  full writeup in `PHASE1_SMOKE_TEST.md`). First run's naive "did DER go down" success check
  reported success on a genuinely broken result (CER exploded to 1.63, every prediction
  diverged from the reference) — caught by actually reading the training log, not trusting
  the summary. Root cause: an undertrained model's greedy decoding degenerating into runaway
  repeated bytes. Fixed for real: `generate_predictions` now uses `no_repeat_ngram_size=3`
  (a genuine generation-quality improvement, not a one-off patch), and the smoke test's
  success check now requires CER to actually improve and skeleton violations to not spike,
  plus prints sample predictions so results can be read, not just trusted from a number.
- Second run (200 examples, 8 epochs) still isn't a good model — expected, that's ~3% of
  Yorùbá's real training set — but the honest check correctly reported
  `pipeline_healthy: false` this time, and the sample predictions show the model genuinely
  attempting Yorùbá diacritization (not noise), a real if small learning signal.
- **User asked directly whether pulling large files locally is ever necessary — it isn't.**
  Chose "leave checkpoints on Kaggle" over pushing to HF Hub for now. Added
  `--output-file-pattern` to `scripts/kaggle/run_kernel.py` so only small text/log/json
  artifacts get pulled automatically; the training smoke test's checkpoint now lives under
  `/kaggle/working` (so Kaggle retains it, browsable from the kernel's own page) but is never
  auto-downloaded. This fix came from a real, mid-session problem: the first smoke-test run
  saved its checkpoint outside `/kaggle/working` entirely (ephemeral, gone after the kernel
  session) as a rushed first fix; the second attempt at pulling it back (before that fix)
  broke mid-download at ~1.25GB and wasted real time. Both local pulls of the large checkpoint
  were deleted afterward per explicit user instruction to clean up unnecessary downloads.

**What's next (the real Phase 1 run):**
1. Run `scripts/train_byt5.py` (or a Kaggle kernel following `train_smoke/`'s pattern, scaled
   up) with the FULL training set and a realistic epoch count, per language.
2. Watch whether the random-capitalization artifact seen in the smoke test's sample
   predictions persists with more data, or was purely an undertraining symptom.
3. Train the BiLSTM-CRF and zero-shot-LLM baselines (not yet implemented) for comparison.
4. Run the Cohen et al. complexity-profiling pass.

**Open decisions / things to know:**
- Checkpoints from real training runs will need retrieving from Kaggle's kernel-output page
  manually if they're ever needed off-Kaggle (e.g. for Phase 3's HF Hub release) — no
  automated push-to-HF-Hub step exists yet, since the user chose "leave it on Kaggle" for now
  rather than wiring that up immediately.
- `PHASE1_SMOKE_TEST.md` has the full before/after numbers and sample predictions from both
  smoke-test runs — worth reading before assuming what "the model doesn't work yet" means at
  this stage; the qualitative read (real diacritics attempted, not noise) matters as much as
  the metrics here.

---

## 2026-09-03 (5) — Claude (Claude Code)

**Branch:** `feature/kaggle-setup` (off `development`, not yet merged)

**What changed:**
- Built and **verified end-to-end** the Kaggle GPU infrastructure so Phase 1 training
  doesn't need the team's A100s reconfigured (the MLOps engineer who set those up was
  unavailable). Full path: `scripts/kaggle/push_code_dataset.py` (packages code as a
  private Kaggle Dataset — no GitHub credential ever touches Kaggle) →
  `scripts/kaggle/run_kernel.py` (generic push/poll/pull, reusable for the real training
  kernel later) → `scripts/kaggle/smoke_test/` (proves the whole pipeline works before
  any training code exists).
- **Real infrastructure bug found and fixed along the way**: the dataset-exists check used
  `kaggle datasets list -m`, which paginates and doesn't guarantee a newly-created dataset
  appears — silently missed it and tried `create` again instead of `version`, erroring on
  "title already in use." Fixed to query the specific dataset directly via
  `kaggle datasets metadata` (a real exit-code-based existence check).
- **Real GPU correctness bug found and fixed**: the first smoke-test run showed
  `torch.cuda.is_available() == True` on a Kaggle-assigned Tesla P100, but the pre-installed
  PyTorch build no longer supports the P100's compute capability (sm_60) — any real op
  would fail despite the naive check passing. Fixed two ways: (1) pinned
  `"machine_shape": "NvidiaTeslaT4"` in `kernel-metadata.json` instead of leaving GPU
  assignment to chance, (2) the smoke test now runs an actual CUDA matmul, not just the
  availability check. **Re-verified live on a real Tesla T4 — genuine CUDA compute
  confirmed working, not just "GPU visible."**
- Also found: `kaggle.json` credentials had been downloaded directly into the repo folder
  (caught immediately — confirmed via `git log --all` it never touched any commit, moved
  to the standard `~/.kaggle/` location, added a `.gitignore` safety net for credential
  files in general). See the separate `chore/gitignore-credential-safety-net` branch (not
  yet merged) for that specific fix.
- Windows gotcha: `kaggle kernels output`'s log-pulling hit the same cp1252 console-encoding
  crash seen before with diacritic text, but `PYTHONIOENCODING=utf-8` alone didn't fix it
  this time (that mainly affects stdout, not file writes) — `PYTHONUTF8=1` does. Documented
  in the README's new Kaggle section.
- Added `kaggle` as a new optional dependency group in `pyproject.toml`.

**What's next (Phase 1):**
1. Write the actual training script (`src/afrinorm/models/` is still an empty stub) —
   fine-tune ByT5-small per AfriADR language.
2. Package it as a Kaggle kernel (same pattern as `smoke_test/`) and run it via
   `scripts/kaggle/run_kernel.py`.
3. Train the BiLSTM-CRF and zero-shot-LLM baselines for comparison.
4. Run the Cohen et al. complexity-profiling pass and compare predicted vs actual
   difficulty ranking.

**Open decisions / things to know:**
- `~/.kaggle/kaggle.json` exists on this machine now (outside the repo, correctly). Whoever
  picks this up on a different machine needs their own copy there before
  `scripts/kaggle/*.py` will authenticate.
- The `afrinorm-code` Kaggle dataset and `afrinorm-smoke-test` kernel both exist under the
  `atwine` Kaggle account now (private). Re-running `push_code_dataset.py` after further
  code changes pushes a new dataset version automatically.
- ~~Two small fix branches are still sitting unmerged~~ — resolved: both merged into
  `development` in the same session as this entry, alongside this branch (see the merge
  conflict this note was resolved from — all three branches landed together).

---

## 2026-09-03 (4) — Claude (Claude Code)

**Branch:** `main` (merged, via PR)

**What changed:**
- Full promotion workflow completed: `development` → `staging` (reviewed) → PR to `main`
  ([atwine/afrinorm#1](https://github.com/atwine/afrinorm/pull/1)) → merged on the user's
  explicit go-ahead. `main`, `staging`, `development` are all in sync as of commit
  `76df11f` (main's merge commit) / `4583a03` (the content itself).
- Second independent review (`open-code-review-delegate`) run before the PR per the
  standing rules — found one trivial unused-variable nit, fixed on its own branch
  (`chore/ocr-delegate-nit`), merged through the same development → staging path first.
- Separately (not part of this repo): researched Kaggle vs Colab for Phase 1 GPU compute,
  since the team's A100s are set up but the MLOps engineer who configured them is
  temporarily unavailable. Recommendation: Kaggle, via its genuine first-party headless
  API (`kaggle kernels push/status/output` — push a notebook that clones this repo and
  runs the training script, runs in the background on Kaggle's GPUs, pull results back
  via the API). Colab's only comparable headless path is too new/unverified to rely on
  for a paper deadline, and its safe path is still "sit in a browser tab." Free Kaggle
  quota (~30 GPU-hr/week, P100/T4x2, ~9-12hr sessions) comfortably fits this task (a few
  thousand sentence pairs per language, likely well under an hour of training each).

**What's next (Phase 1, see `docs/design.html` Section 7):** superseded by entry (5) above
— the Kaggle plan sketched here became real, verified infrastructure in that entry.

**Open decisions / things to know:**
- No training script exists yet (`src/afrinorm/models/` is still an empty stub) — that's
  the actual next piece of code to write, before any Kaggle notebook can run it.
- The wol/yor ellipsis-encoding gap documented in `VALIDATION.md` is still there
  (deliberately not fixed, see the entry below) — worth another look if it turns out to
  matter once real model hypotheses (not the no-op baseline) are scored on those two
  languages.

---

## 2026-09-03 (3) — Claude (Claude Code)

**Branch:** `fix/phase0-code-review-findings` (off `development`, not yet merged)

**What changed:**
- Ran an 8-angle code review (`staging..development`) before that diff could promote toward
  `main`, per the standing branching rules — 8 findings reported (6 CONFIRMED, 2 PLAUSIBLE),
  all fixed. See CHANGELOG's "Fixed" section for the full list; highlights: a silently-discarded
  orphan combining mark, a silent length-mismatch truncation in DER/WDER, unvalidated config
  fields that silently corrupted instead of raising, duplicated diacritic-scanning logic between
  `metrics.py` and the inspection script (now one shared public function), redundant per-pair
  computation in `evaluate_all` (now one shared pass), and no error resilience in the inspection
  script's main loop (one language failing used to lose every language's results).
- Added `skeleton_violation_rate` as a new diagnostic in `evaluate_all`'s output — surfaces how
  often DER/WDER hit the known over-penalization edge case, rather than that risk staying silent.
- **That new diagnostic immediately found two real, previously-invisible AfriADR data-quality
  issues** on live data, not synthetic: bbj/fon/ibo's `target` column used U+00A0 (non-breaking
  space) where `text` used a plain space at the same position — fixed by normalizing whitespace
  variants in `_to_letter_units`. wol/yor have a smaller residual (U+2026 ellipsis vs literal
  `"..."`, ~1.8%/0.26% of rows) — documented as a known, understood, deliberately-not-fixed gap
  in `VALIDATION.md` rather than either silently ignored or over-engineered away.
- All 29 tests pass (up from 22), `ruff check` clean, `scripts/inspect_afriadr.py` re-run
  end-to-end against live data with the fixes in place — `VALIDATION.md` and
  `phase0_validation_raw.json` regenerated.

**What's next:** merge this into `development` (pending user go-ahead), then continue the
promotion workflow: `development` → `staging` (already reviewed via this pass) → a second,
independent review (`open-code-review-delegate`) right before → PR `staging` → `main`, merge
only on the user's explicit approval. Then Phase 1 (see the entry below).

**Open decisions / things to know:**
- The wol/yor ellipsis-encoding gap is a real, if small, residual — worth a look before Phase 1
  scores real model hypotheses on those two languages if it turns out to matter more once
  hypotheses (not a no-op) are involved.
- GPU research done separately (Kaggle vs Colab for Phase 1) — see the user-facing summary in
  this session; not written into this repo since it's an infra decision, not code, but worth a
  note here so it isn't lost: recommendation was Kaggle's `kaggle kernels push/status/output`
  API over Colab, since Colab has no mature first-party headless path yet.

---

## 2026-09-03 (2) — Claude (Claude Code)

**Branch:** `development` (housekeeping only — no new feature work this entry)

**What changed:**
- Merged and pushed `feature/phase0-eval-harness` → `development` (now at commit
  `c20519e`). Phase 0 is fully live on `origin/development`, not just local.
- Did a documentation pass across README, CHANGELOG, and this log to make sure nothing
  reads as stale relative to the merged state (branch names, "not yet merged" language,
  etc.) — see the entry below for the Phase 0 work itself, which is unedited/historical.

**What's next:** unchanged — Phase 1 on the A100 machine. See the entry below for detail.

**Open decisions / things to know:** unchanged from the entry below.

---

## 2026-09-03 — Claude (Claude Code)

**Branch:** `feature/phase0-eval-harness` (off `development` — merged and pushed as of the
entry above; kept as-written below since it's a historical record of the branch state at
the time this work was done, not a live status)

**What changed — Phase 0 complete:**
- Set up a project venv (`.venv/`, Python 3.12, **not** committed). CPU-only torch 2.7.1
  installed deliberately (not the default CUDA-bundled PyPI wheel, which is ~2.5GB vs
  ~200MB for CPU) — this laptop has only a 6GB GPU, real training happens on the A100
  machine. See README's Install section for the exact commands.
- Built and validated the eval harness (`src/afrinorm/eval/metrics.py`): CER/WER via
  `jiwer`, BLEU/ChrF via `sacrebleu`, and DER/WDER implemented from scratch (no library
  has them) — full definition and reasoning in the module docstring.
- Built the config loader (`src/afrinorm/data/config.py`) and the real AfriADR data
  loader (`src/afrinorm/data/afriadr.py`).
- **Pulled real AfriADR data and inspected it directly** rather than trusting the paper
  description — confirmed columns (`text`/`target`), real per-split row counts, and that
  the top-level `diacritics/{lang}.tsv` file is a duplicate of the `test` split, not a
  combined file (would have silently double-counted data if assumed otherwise).
- Wrote real `configs/languages/{bbj,fon,ibo,wol,yor}.yaml`, with diacritic inventories
  derived by actually scanning the real diacritized text, not guessed.
- 22 unit tests (hand-computed expected values) + a real-data sanity pass
  (`scripts/inspect_afriadr.py` → `VALIDATION.md`): a "no-op" baseline against real
  AfriADR test data gives DER=1.0000 exactly across all 5 languages (mathematically
  correct for "restore nothing") and CER that tracks known linguistics — Yorùbá highest
  (34.2%), Wolof lowest (4.8%). All tests pass, `ruff check` clean.
- Caught and fixed two real bugs along the way: a WDER aggregation bug (was counting
  1 error per *sentence* instead of per actual *word*), and an unanchored `data/` rule
  in `.gitignore` from the scaffolding step that was silently excluding the
  `src/afrinorm/data/` package.

**What's next (Phase 1, see `docs/design.html` Section 7):**
1. Fine-tune ByT5-small per-language on the 5 AfriADR languages — this needs real GPU
   memory, do it on the A100 machine, not this laptop.
2. Train the BiLSTM-CRF and zero-shot-LLM baselines for comparison.
3. Run the Cohen et al. complexity-profiling pass and compare predicted vs actual
   difficulty ranking.

**Open decisions / things to know:**
- No `HF_TOKEN` set — pulls from HuggingFace Hub are unauthenticated (slower, rate
  limited). Fine for Phase 0's small TSV files; worth setting one before Phase 1 pulls
  model weights or larger data.
- `.venv/` is gitignored, not committed — whoever picks this up (including on the A100
  machine) needs to run the Install steps in README fresh. Consider a `uv.lock` once `uv`
  is set up somewhere, for fully reproducible installs.
- Windows console encoding gotcha: printing diacritic-heavy text directly to a Windows
  terminal can crash with `UnicodeEncodeError` (cp1252). Scripts write UTF-8 to files
  instead of relying on console printing for anything with real diacritics.

---

## 2026-09-02 (2) — Claude (Claude Code)

**Branch:** `development` (no branch work this entry — repo housekeeping only)

**What changed:**
- Corrected the branch model. It's `development` → `staging` → `main`, not just
  `development` → `main` as originally set up — `staging` was missing. Added it (branched
  off `development`, pushed to `origin/staging`). All three branches currently point at the
  same commit (the scaffolding commit) since nothing has diverged yet.
- Repo pushed to GitHub: https://github.com/atwine/afrinorm (private). Default branch is
  `main`. `gh` auth needed a scope refresh (`workflow`) to push `.github/workflows/` — done.

**What's next:** unchanged — Phase 0 (pull AfriADR, build the eval harness). See the entry
below for full detail.

**Open decisions / things to know:**
- Branching rule, now accurate: new work branches off `development`, gets reviewed, merges
  to `development`. Promotion `development` → `staging` → `main` happens later, each step
  needs the user's explicit go-ahead — never push any of the three directly.

---

## 2026-09-02 — Claude (Claude Code)

**Branch:** `feature/project-scaffolding` (off `development`, not yet merged)

**What changed:**
- Repo initialized. Branching model in place: `main` (production, untouched beyond an
  initial placeholder commit) → `development` (integration branch) → feature branches.
- Full project scaffolding created: `src/afrinorm/` package (`cli.py`, `data/`, `eval/`,
  `models/`, `api/` — all empty stubs, no real logic yet), `configs/languages/TEMPLATE.yaml`,
  `pyproject.toml` (deps: torch, transformers, datasets, evaluate, sacrebleu, pyyaml, typer;
  optional groups `api` and `dev`), `tests/`, `docs/design.html` (copy of the full design doc —
  problem statement, methodology, dataset survey, phased plan), LICENSE (Apache-2.0),
  README, CHANGELOG.
- Nothing installed yet, no dependencies pulled, no data downloaded, no model code written.
  This commit is structure only.

**What's next (Phase 0 of the build plan, see `docs/design.html` Section 7):**
1. Pull the AfriADR benchmark (masakhane/AfriADR on HuggingFace) and inspect it directly.
2. Build the CER/WER/DER/WDER/BLEU/ChrF eval harness in `src/afrinorm/eval/` and validate it
   by reproducing a published number (mT5_base_yoruba_adr scores from Ayoola et al. 2026)
   before writing any training code.
3. Fill in the YAML config schema against all 5 AfriADR languages.

**Open decisions / things to know:**
- Package/env tool: using `uv` conventions in pyproject.toml (no `uv.lock` committed yet —
  hasn't been run). If picking this up in an environment without `uv`, plain
  `pip install -e .` from repo root works too.
- GitHub remote: not yet created. Repo is local-git-only so far — confirm with the user
  before pushing anywhere.
- Branching rule to keep following: no direct commits to `development` or `main`. New work
  in its own branch, merge to `development` only after the user has seen the diff and said
  go, `main` only reachable via a reviewed PR the user explicitly approves.

## 42. 2026-10-19: full draft rewritten, six figures from code

- PAPER_DRAFT.md now reflects every final result: 5.5 Ewe (three seeds, ablation, coverage
  Table 8), new 5.6 error analysis, Methods (five seeds, new 4.5 joint training, ByT5-base),
  6 (five-seed Table 9, PENDING 1b/1c applied, Chen et al. 2024 credited), 7 rewritten
  (7.1 limitations, 7.2 future work), 8, 9.1 (release statement with [ACE organisation],
  [repository URL], [collection URL] placeholders), 9.4 (37.8 GPU-h, 14.1 + 2.2 CPU-h),
  abstract, 1, 2 (Gorman & Pinter 2025 and Janssen 2026 added, both checked against Crossref /
  ACL Anthology), new title, keywords, Appendices B (five seeds), E, F.
- scripts/make_paper_figures.py draws Figures 2-7 into paper_figures/ (PNG + PDF);
  render_paper_html.py inlines them. Artifact: https://claude.ai/artifact/PVn5N9u9cTMabMZgt5L4wi (v4).
- Still open before submission: front matter (authors, affiliations, funding, ethics
  determination), reference audit D13 (Coto-Solano: arXiv 2512.19630 is December 2025; the bib
  says LREC 2026, unverified), Ojo 2026 thesis not cited (unread), LRE formatting.
- Release gap: the joint-training code (scripts/train_joint_server.py, TrainConfig.eval_group_sizes)
  lives on gpu-runs/gpu-approved, not on development. Merge it before the public release.

## 43. 2026-10-19: whole paper rewritten for flow and plain language

- User feedback: sentences hard to follow, ideas out of place (e.g. §3 pointing to §5.2), too
  much jargon. Rewrote title to §9 top to bottom with the paper-writing-coach rules; every number
  kept (checked against the previous draft and paper_tables/).
- New structure: §3 has subsections in pipeline order (3.1 adding a language, 3.2 text
  preparation, 3.3 model, 3.4 skeleton projection, 3.5 scoring). All methods moved to §4 (4.1
  data, 4.2 training incl. Ewe epochs and decoding, 4.3 joint model, 4.4 metrics, 4.5 baselines and
  calibration). §5 results only: 5.1 main, 5.2 joint, 5.3 ByT5-base, 5.4 baselines, 5.5
  calibration, 5.6 new languages, 5.7 errors. §6 renamed "Diacritic complexity and difficulty".
- Workflow diagram is now Figure 1 (file renamed figure1_workflow.*); config listing Figure 2.
- Fixed: broken LaTeX control characters in the old Ewe paragraph; wrong claim that bbj has the
  highest DSS (Fon does); abstract reworded from the user's comment (248 words).
- Cut on purpose (user may restore): the §7 paragraph on defects found at full scale; the Igbo
  BiLSTM single-run near-tie detail; the Bambara 14% no-break-space detail.
- Front matter: author list, affiliations (ACE, IDI, Makerere SCS) and corresponding email added;
  which author has which affiliation is still a placeholder.

## 44. 2026-10-19: figures redesigned one at a time, figure folder indexed

- User picked one of five drafts for each figure: 1 = E (vertical workflow with close-ups),
  2 = A (annotated bbj.yaml), 3 = D (DER against training size), 4 = E (joint gain by language
  and by seed, with p-values), 5 = B (grouped bars by approach), 6 = B (one block chart per
  language: width = share of words, height = error rate, area = share of errors), 7 = C (DSS
  against DER in a large panel, DTS, RS and density in three small panels).
- §1/§3 wording corrected: adding a language means a config file, a data loader and a run script;
  shared training and scoring code unchanged (commit aa668d8 is the evidence).
- paper_figures/ is the figure folder: PDF (vector, fonts embedded, master for the journal) and
  PNG (300 dpi, reading copy). paper_figures/README.md is an index written by
  scripts/index_paper_figures.py: section and line of each figure, drawing function, result
  files read, sizes, smallest text. tests/test_paper_figures_index.py fails when it is stale.
- LRE artwork rules (read 2026-10-19 on the journal's submission-guidelines page, recorded in the
  index): EPS preferred for vector, bitmaps 600 dpi for colour diagrams, files named Fig1.eps
  etc., width 174 mm (or 119 mm if LRE is a small-format journal, unconfirmed), lettering 8 to
  12 pt, no captions inside figures, captions start with bold "Fig. 1" and no full stop.
- Gap for formatting time: smallest text is 4.4 to 4.8 pt in Figures 1 and 2 and 6.4 to 7.0 pt in
  Figures 3 to 7, below the 8 pt asked. Figures 1 and 2 are 183 mm wide, over the 174 mm limit. Figures 4 to 6 carry a one-line note inside the image that
  the journal would want in the caption. Not changed yet; user to decide.
- LRE has a "special focus: less-resourced languages" track; the cover letter must say so if
  the paper goes there. User to decide.

## 45. 2026-10-19: methods (Sections 3 and 4) reviewed with the writing coach

- Every methods claim checked against code and results. Corrected: the joint model's tag pushes
  two Fon sentences over the length limit (one train, one validation, none in test), not four;
  the ByT5 tokenizer counts an end token, so only 511 bytes of text fit
  (results/afriadr_length_audit.json, scripts/afriadr_length_audit.py). "Every loader has the
  same form" narrowed to the AfriADR and MAFAND-MT loaders (the YAD loader differs). DER defined
  per marked letter, as the code counts it, not per mark. SVR "near zero" replaced by the
  measured cause: the residual SVR equals the input-versus-reference SVR in the data (wol 1.8%,
  yor 0.3%). The test split is now described as kept out of training and model choice (the
  n-gram audit counted test references, so "used only once" was not true).
- New in the text: the 511-byte limit and how many test sentences exceed it (fon 32, yor 18,
  wol 11); plain-language definitions of epoch, batch, learning rate, seed, checkpoint, CER,
  splits and greedy decoding; LLM sampling options not set, single run.
- Six references added after checking: Xue et al. 2022 (ByT5), Wolf et al. 2020 (Transformers),
  Papineni et al. 2002 (BLEU; Crossref says 2001), Popović 2015 (chrF), Huang et al. 2015
  (BiLSTM-CRF, arXiv), Grattafiori et al. 2024 (Llama 3, arXiv). AWQ not cited: only a 2025
  magazine version is on Crossref.
- Methods prose 1,552 -> 2,254 words (mean sentence 15.1 -> 16.8 words, longest 34). Reading copy
  v18 highlights only this round (render --since 2026-10-20).

## 46. 2026-10-19: results (Section 5) reviewed with the writing coach

- Every number in Section 5 checked against results/ and the saved predictions. Corrected:
  (1) the claim that the LLM's diacritic precision "does not depend on" the alignment limitation
  was false: precision uses the same alignment (metrics.py, compute_diacritic_precision
  docstring). The LLM's per-sentence outputs were not kept (the checkpoint .jsonl is deleted at
  the end of a run), so its marks-only gap cannot be measured. Section 5.4 now says DER is an
  upper bound, precision a lower bound, and the gap on marks alone is unmeasured; the same false
  sentence in 7.1 was replaced. (2) Joint run time 169 to 173 min (168.6, 172.8, 169.2), not 168
  to 172, also in Appendix A; separate models 175 to 177 min per seed. (3) Ewe CER 0.0111 -> 0.0098
  stated instead of "changed little". (4) The earlier single runs differed in more than two
  settings ("among other differences"). (5) "The marks that went wrong were tone marks" ->
  "nearly all": over 99% of missed and added marks in fon and bbj (seed 45).
- Verified and now explicit: 0 of 22,701 joint test outputs contain a language tag (saved
  predictions); 27 Wolof and 4 Yorùbá test sentences have input letters that differ from the
  reference (mostly "..." versus "…").
- Plain-language additions: what DER means in marked letters per hundred, what the sign-flip test
  asks, what an upper bound means here. The "will be released as the default" sentence left
  Results (it is a plan, kept in 9.1 and 7).
- Still to settle in later rounds: the 5.4 paragraph comparing with Toyin and Ayoola is
  interpretation and may move to the Discussion; the abstract and conclusion say the LLM "made
  more errors on all five languages", true as scored, to be tightened when those sections come up.

## 47. 2026-10-19: Sections 6 and 7 reviewed with the writing coach; stopped for the day

- Section 6: the bullet list of the four measures became prose. Density was misdescribed as "the
  share of letters that carry a mark"; the code (complexity.py) computes marks per letter, so a
  letter with two marks counts twice. Fixed. The earlier single-run correlations (0.6, 0.4, 0.1,
  0.1) were recomputed by hand from Table 9 and the earlier order (ibo < yor < wol < fon < bbj)
  and match. Spearman's rho is now explained in one sentence.
- Section 7: opens by restating the gap in the introduction's own words. The comparison with Toyin
  et al. and Ayoola and Olukanmi moved here from 5.4 (user's choice). The claim that more data is
  "likely" to help more than a larger model is now marked as an untested hypothesis. Limitations
  are prose paragraphs without bold labels, each with its direction and size.
- New limitation with numbers: the 511-byte cut raises DER by at most 0.089 -> 0.073 (wol),
  0.096 -> 0.092 (yor), 0.330 -> 0.323 (fon), seeds 45-46; ranking unchanged
  (results/length_cut_effect.json, scripts/length_cut_effect.py).
- Prose 1,192 -> 1,584 words; longest sentence 76 -> 39 words. HTML reading copy v20.

**Resume here tomorrow:** the coach order continues with the Introduction (Section 1), then
Related Work (2), the Conclusion (8), Section 9 and the Abstract last. Same process each round:
reread, check every claim against results/ and the code, rewrite in plain prose with no lists,
measure with check_prose.py, rebuild and republish the HTML (render --since 2026-10-20 so only new
edits are highlighted; use the next day's date tomorrow), commit, present. Open items to carry:
the abstract and conclusion say the LLM "made more errors on all five languages" (true as scored;
tighten); run-in bold labels still used in 5.6 ("Ewe.", "Bambara and Twi.") and possibly
elsewhere, so ask whether to keep them; Discussion length grew by about 400 words; front-matter
affiliation mapping still missing; nothing pushed since fb6d07c.

## 48. 2026-10-19: docs brought up to date; code and security review before the push

- Docs: README (five-seed results, joint model, ByT5-base, three Ewe seeds, the corrected
  "adding a language" recipe, paper tooling, 511-byte limit), CHANGELOG (catch-up since
  2026-09-15), docs/PRESENTATION.md (old ranking, Fon not Ghomálá' has most forms, LLM baseline
  done, 55-82% not 55-84%, next steps), docs/DEVELOPMENT.md (YAD loader signature, five-seed
  history), CONTRIBUTING.md. Still stale and left alone: docs/design.html (the original plan)
  and COMPLEXITY_PROFILE.md (three-seed DERs); both need a pass before any public release.
- Security review of origin/development..HEAD: gitleaks over 25 commits found nothing; no
  server names, accounts, local paths or IPs in added lines; only personal data is the author
  list and corresponding email. /security-review could not run (session folder is not a git
  repo), so the same checks were run by hand.
- Code review (two-axis skill). Fixed: Popović bib entry malformed; HTML copy showed raw BibTeX
  accents (render_paper_html.latex_text); markdown-it-py added to the [paper] extra; charset
  meta in the HTML template (no doctype on purpose: the artifact host adds it); dead code in the
  renderer; a vacuous test; an unsafe font-size regex and empty min() in the figure index; a
  zero-division guard; path bootstrap in afriadr_length_audit.py; Figure 2 no longer says the
  config "locks" letters (no code reads skeleton_preserving); "nearly all wrong marks were tone
  marks" scoped to Fon and Ghomálá' (in error_analysis.json the share is 0.7% ibo, 49% wol, 75%
  yor); Figure 6 caption "proportional to". The 22,701 tag-leak count now has a script and JSON
  (scripts/joint_tag_leak_check.py, results/joint_tag_leak.json).
- Correction to entry 47: "leaving the long sentences out" was not a valid upper bound (it
  changes DER's denominator). scripts/length_cut_effect.py now reports the assumption-free bound
  (marked letters beyond the cut: wol 1.6%, fon 1.5%, yor 0.5% of marked letters, so the ranking
  cannot change) and DER scored before the cut (wol 0.089 -> 0.074, yor 0.096 -> 0.092, fon
  0.330 -> 0.322). Section 7.1 and results/README.md updated.
- Reported, not changed (judgement calls): duplicated language-colour and name tables across
  scripts, unused helpers in _paper_diagrams.py, 54 new lines over 100 characters (ruff does not
  enforce E501; the repo already has about 90), Figure 1 close-up shows a config and loader but
  no run script, the 5.6 run-in labels, "8.7 epochs" uses the rounded 63%, the abstract and
  conclusion LLM sentence, joint code still only on gpu-runs.
- Nothing pushed. Waiting for the author's yes to push development to the private
  atwine/afrinorm.

## 49. 2026-10-20: CI pip-audit job audits the pins without installing them

**Branch:** `fix/pip-audit-no-install`, off `development` 0be0f07, in worktree
`../afrinorm-worktrees/fix-pip-audit-no-install`. Merged into `development` as PR #32 on
2026-10-20.

The `python-deps` job in `.github/workflows/security-scans.yml` failed on every push before
auditing anything: pip-audit tried to install each pins file, and pyyaml 6.0.0 does not build
on Python 3.12, while `torch==2.10.0+cu128` is not on PyPI. It now runs
`pip-audit --strict --disable-pip --no-deps` on a copy of each file with local version labels
(`+cu128`) removed, so torch 2.10.0 is audited too. The pins files are unchanged. Verified
locally with pip-audit 2.10.1 in a clone with Unix line endings, as CI sees them. Both files
are audited to the end: 49 distinct advisories in `requirements-kaggle.txt`, 7 in
`scripts/server_requirements_pin.txt`, the same set as on 2026-10-15. The job therefore stays
red on real findings. What to do about them is item 2 of
`handoff/SECURITY_SCANS_2026-10-15.md`, still open for the user.

On GitHub (run 39456160571) the job ran to the end with the same counts as the local run: no
install errors, nothing skipped, torch checked as 2.10.0.

**Next:** item 2 above (what to do about the advisories) is still the user's call.

## 50. 2026-10-20: Introduction (Section 1) reviewed with the writing coach

- Every claim in Section 1 checked against results/, the code, Section 2 and the cited sources
  (FastTrack get_paper and verify_reference). Corrected: (1) "Yorùbá alone has four separately
  published systems" -> "at least four": Section 2 says Gali and Muhammad compared their model
  with five released Yorùbá models, and Orife et al. 2020 (arXiv 2003.10564) is a further
  neural system with released models, not yet cited. (2) "built one language at a time" -> "most
  ... built one language at a time", and Chen et al. 2024 (36 African languages, restoration
  trained with translation, no released implementation found) now named, as in Section 2.
  (3) "each evaluated on its own test set" -> "different test sets ... most of their scores":
  Olawole et al. and Gali and Muhammad both use YAD. (4) "three languages from a second corpus"
  -> Ewe, Bambara and Twi from MAFAND-MT, the corpus AfriADR was built from; only Ewe carried
  enough marks to evaluate (5.6). (5) Byte-level evidence bounded to what the abstracts say:
  Stankevičius matched earlier systems with less training data; Coto-Solano found character-level
  models best for Bribri and Cook Islands Māori, reliable from about 10,000 words. (6) The joint
  result stated as a three-seed mean (results/extra_runs_summary.json: lower in all five).
  (7) Contributions named (system, evaluation, analysis) instead of numbered, per the coach.
  (8) The roadmap now includes Section 9.
- Reference D13 closed: Coto-Solano et al. is registered with Crossref as LREC 2026, pages
  3470-3483, matching the bib.
- FastTrack: run_duplication_test on the gap found no published reusable multi-language African
  restoration system among the nearest neighbours; check_gap_saturation returned thin counts that
  the tool itself flags as a retrieval artefact, so it is not evidence either way.
- Prose 555 -> 648 words; mean sentence 17.3 -> 15.8 words, longest 34 -> 31. Reading copy v22
  (render --since 2026-10-21). paper_figures/README.md re-indexed for the shifted line numbers.

**Next:** Related Work (Section 2), then the Conclusion (8), Section 9 and the Abstract. Open for
the user in Section 2: cite Orife et al. 2020 and Ayogu and Abu 2021 (a classical-ML Yorùbá
restoration study on corpus quality) or not. Carried: the abstract and conclusion LLM sentence,
the 5.6 run-in labels, the affiliation mapping.

## 51. 2026-10-20: Related Work (Section 2) reviewed with the writing coach

- Every citation in Section 2 checked against its abstract (FastTrack get_paper), or against the
  earlier audit where no abstract was available (De Pauw 2007, Gorman and Pinter 2025, Malema
  2022, confirmed 2026-09-15). Corrected: "AfroBench provides a test set" -> AfriADR provides
  training, validation and test splits (4.1); "advanced one language at a time" -> "most";
  the gap paragraph's "the neural systems each target one language" now names the one
  multilingual study without a released implementation (Chen et al. 2024); Gali and Muhammad
  scored six Yorùbá models under one protocol and released code (one language only, which the
  text now says); Toyin et al.: smaller models hallucinated; Stankevičius: matched earlier
  systems with less data; Náplava 2021 released code; Cohen and Pinter's structural measure
  "had the strongest association with restoration accuracy" (their wording).
- User's choices: run-in bold labels kept in Section 2 and in 5.6. Orife et al. 2020 (arXiv
  2003.10564, AfricaNLP at ICLR 2020, seven authors from the arXiv page) added to the Yorùbá
  systems and to the references; the Introduction now says "at least five". Ayogu and Abu 2021
  not added.
- Prose 680 -> 752 words; mean sentence 13.3 -> 13.7, longest 34 -> 29. Reading copy v23. All
  203 tests pass.

**Next:** Conclusion (Section 8), Section 9, then the Abstract.

## 52. 2026-10-20: Conclusion (Section 8) and Section 9 reviewed with the writing coach

- Conclusion: "built one language at a time" -> "mostly"; the DER range stated as a five-seed
  mean with its languages; the joint result as a three-seed mean; the LLM sentence tightened
  (carried item): "As scored, ... made more errors on all five languages, partly because it
  changed the letters of most sentences" (5.4: letters changed in 57% to 83% of sentences);
  "words whose tone marks vary" -> "words that appeared in training with more than one marked
  spelling" (5.7: 75% and 67% of word errors in Fon and Ghomálá'). "Open system" kept, matching
  the title; it depends on the release in 9.1 happening before publication.
- 9.1: "Every number ... through committed scripts" was too wide. Tables and figures are
  scripted; the compute totals (9.4) and the earlier single-run correlations (Section 6) were
  computed by hand, and the text now says so.
- 9.4: the 20.5 GPU-hours summed every mailbox job (afrinorm-gpu-mailbox/status/), including
  32 minutes of smoke tests and status jobs (0001, 0002, 0005-gpu-check, 0005-retry-base-smoke,
  0007-joint-smoke). The named final experiments took 20.0 h (results/gpu/*/PROVENANCE.json); the
  text now gives 20.0 + 0.5. Total 37.8 unchanged. Long sentence split.
- Verified unchanged: AfriADR Apache-2.0 with train/dev/test splits (dataset card); MAFAND-MT
  CC BY-NC 4.0, news texts under their own licences, GPL-3.0 LICENSE beside an Apache-2.0 code
  note (repository page); loaders read masakhane/AfriADR and masakhane-io/lafand-mt; no corpus
  files tracked.
- Prose: Conclusion 154 -> 178 words (mean 19.2 -> 22.2); Section 9 551 -> 600 words, longest
  sentence 49 -> 34.

**Next:** the Abstract, then promotion of development to staging.

## 53. 2026-10-20: Abstract reviewed with the writing coach; section review complete

- Abstract matched to the reviewed sections: "each built for one language" -> "mostly ... one
  language at a time"; "the intended meaning is lost" -> "leaving words ambiguous" (Chen et al.
  found translation into English largely unaffected, so "lost" was too strong); DER range as a
  mean over runs; joint result over three runs; the LLM sentence as in the Conclusion (carried
  item closed); the error-analysis sentence as in 5.7.
- 247 -> 248 words (mean sentence 19.0 -> 19.1, longest 27 -> 26). Kept under 250 because
  Springer journals usually set 150 to 250; LRE's own limit was not confirmed (its guidelines
  page needs a sign-in).
- Every section has now had a claim-by-claim round. Reading copy v24 highlights all 18
  paragraphs changed on 2026-10-20 (render --since 2026-10-20, baseline 0be0f07).

**Still open:** affiliation mapping in the front matter; "open system" depends on the release
before publication; LRE abstract limit and figure sizes (entry 44) at formatting time;
pip-audit advisories (item 2 of SECURITY_SCANS_2026-10-15.md).

**Next:** promote development to staging (user's plan for 2026-10-20 evening).

## 54. 2026-10-20: gpu-approved merged into development; promotion review

- `origin/gpu-approved` (PRs #28 to #31: joint training, model-size and seed options, the GPU
  mailbox runner) merged into `development` at the user's request, so the code behind the joint,
  ByT5-base and Ewe-seed results is promoted with the paper. Merged cleanly; 262 tests pass, ruff
  clean.
- Blast radius of the shared `byt5.py` change proven by running code: with `eval_group_sizes`
  unset, scores, `TrainConfig` defaults and the new guards behave exactly as before for every
  per-language caller.
- Standards, Spec and security reviews of `origin/staging...development` (code only). Fixed here:
  tests for the two `train_byt5` guards and a hand-computed group-metric test; the HTML builder
  now inlines only PNGs from `paper_figures/`; the joint script's docstring now gives the audit's
  1 train / 1 validation / 0 test; the paper's loader line count (61 lines of code without blank
  lines and comments) and the Table 8 sources in 9.1.
- Open for the user (details in the session notes, not in the repo): corpus text inside the
  committed prediction files versus the "does not redistribute" statements; the approved-branch
  gate is not enforced by GitHub; server details in results/gpu and handoff before any public
  release. Follow-ups: a GPU runner state bug, runner hardening, a pinned revision for the
  third-party Yorùbá model, joint-model support in `afrinorm restore`, and smaller cleanups.

**Next:** with the user's yes, publish development and promote it to staging.

## 55. 2026-10-20: development promoted to staging; stopped for the night

- With the user's yes, `development` went to GitHub (940cf72..c233f1c: the approved GPU code merge
  and the review fixes), and `staging` was moved up to the same commit (a7255d8..c233f1c, a
  fast-forward; `staging` had nothing `development` lacked). `staging` is now 110 commits ahead of
  `main` and behind on nothing.
- CI on both pushes (runs 39479562961 and 39479588624): gitleaks and Semgrep pass, including
  Semgrep's first scan of the GPU runner code on these branches; pip-audit fails on the known
  advisories in the two pins files, as expected.
- Reading copy v25 (artifact PVn5N9u9cTMabMZgt5L4wi) has the final text of 2026-10-20.
- `handoff/START_HERE.md` has a dated 2026-10-20 update at the top; the rest of that file is still
  the 2026-10-15 snapshot.
- The user stopped here for the night. Two follow-up sessions were proposed, not started: the GPU
  runner fixes (through a `gpu-runs` PR) and joint-model support in `afrinorm restore`.

**Next:** the pull request from `staging` into `main`. Before it opens: the Open Code Review
delegate review and `interrogate` (the GPU runner is security-sensitive), and `unslop` on the PR
title and body. Only the user merges it. The user's open decisions are listed in entry 54 and in
the START_HERE update.

## 56. 2026-10-21: paper revision in Word, paused during the Methods appendix

- The paper is being revised section by section in the user's Word file
  `build/AfriNorm_paper_draft_2026-10-20.docx`. That folder is gitignored, so the file exists only
  on the user's laptop. The audience is readers outside NLP, such as the user's bioinformatician
  colleagues. Each rewrite is approved in chat first, then written into the file as tracked
  changes by "Claude". Only the user accepts or rejects them.
- **Done:** Abstract, Introduction, Related Work, and Sections 3 and 4.
  - Section 3 is renamed "3. Methods". Section 4 keeps its title and number, so
    cross-references still hold.
  - The Abstract and Introduction changes are accepted. The Related Work (84) and Methods (238)
    revisions wait for the user's review.
  - The body text of every reviewed section is justified, as the user asked. Section 5 (Results)
    onward is untouched on purpose.
- **The Methods review** checked each claim against the code and corrected the metrics
  description: only the five diacritic metrics share one alignment. CER and WER are computed with
  jiwer, and BLEU and ChrF with sacrebleu. It also added what was missing: how Bambara and Twi
  were trained, which systems skip skeleton projection, and the test-set caveat on switching off
  `no_repeat_ngram_size`.
- `PAPER_DRAFT.md` is behind the Word file for all these sections. Copy the accepted text back
  once the user has accepted it, then rebuild the reading copy.
- **In progress at the pause:** additions to Appendix A and corrected Figure 1 and Figure 2
  captions. They are drafted and shown to the user, but not yet in Word; the drafts are in
  `handoff/APPENDIX_A_DRAFTS_2026-10-21.md`. Two blanks remain:
  - the GPU server's Python, `datasets`, `huggingface_hub`, `jiwer` and `sacrebleu` versions
    (only `torch`, `transformers` and `accelerate` are pinned there);
  - the vLLM version of the user's own Llama server, where the LLM baseline ran.

  The user also chooses between two fixes for Figure 2: a caption sentence (recommended), or
  listing all nine metrics in `configs/languages/*.yaml` and redrawing the figure.
- **Found on the way:**
  - The BiLSTM-CRF never uses its validation split; it keeps the model after the last epoch.
  - The configuration files list six `eval_metrics`, while the scoring code reports nine.
  - The Figure 1 projection close-up is a constructed example, not model output.
  - Every dataset and model repository we use last changed before our first download, so their
    versions can be pinned exactly. The drafts file lists them.

**Next:** the user's approval and the two version readings. Then Appendix A and the two captions
go into Word as tracked changes. That write needs tracked edits inside tables and new tracked
tables. It also needs care with the Figure 1 caption, which carries the user's own pending
formatting change. After that, the user picks the next section.

## 57. 2026-10-27: paper revision in Word, Sections 5 to 9

- In the Word file (`build/AfriNorm_paper_draft_2026-10-20.docx`) as tracked changes by
  "Claude", body text justified: figure captions, Appendix A additions, Section 5 (Results),
  Section 6, Section 7 (Discussion, with a new Limitations sentence on the two Section 4.2
  choices that drew on the test split), Section 8 (Conclusion) and Section 9 (9.1 now names the
  hand-read training times and two more source files; 9.4 reordered so its sums add up in
  place). Still to review: the References and Appendices B to F. Every swap was
  checked: validator, reject-all text identical to the previous file, accepted text identical to
  the approved text, and a backup of the previous file. The user has not yet accepted these.
- Figures 1 and 2 were redrawn on branch `paper/figure-fixes` (commit 79ff4f2, not pushed):
  Figure 1 uses a real Yorùbá test sentence and the model's real output; Figure 2 lists all nine
  metrics, now also listed in every `configs/languages/*.yaml`.
- **Release decision (user, 2026-10-27):** strip the `input` and `reference` sentences from the
  31 committed prediction files before the public release, and keep Section 9.1's "AfriNorm
  does not redistribute either corpus". Not done yet. The scripts that read those sentences
  (Figure 1 in `scripts/_paper_diagrams.py`, `scripts/error_analysis.py`, and any rescoring
  script) must then load the corpora through the loaders. Also listed in START_HERE.
- Open, not changed: the joint-model training time reads "168 to 172 minutes" in Section 5.2 and
  Appendix A, at the user's request; the three runs took 168.6, 172.8 and 169.2 minutes, which
  round to 169 to 173. Confirm how the separate-model 175 to 177 was rounded.

## 58. 2026-10-27: the user's Word comments, round 1 (Sections 3 and 4 reordered)

- The user went through the Word file: they accepted or rejected every earlier "Claude" change,
  made 16 tracked edits of their own (still pending) and left 21 comments. That state is locked
  as a read-only copy: `build/locked/AfriNorm_paper_2026-10-27_1908_before-comments.docx`, with
  its SHA-256 in `build/locked/SHA256SUMS.txt` (`build/` is not in git).
- Journal rules checked against the Language Resources and Evaluation author instructions:
  author-year citations in both forms ("(Thompson, 1990)", "Becker and Seligman (1996)"), "&"
  between two authors inside brackets, tables cited in number order, figure captions start
  "Fig." without end punctuation (fix at formatting time), full papers 18 to 25 pages, and a
  data availability statement is required. Nothing on section pointers or scripts in captions.
- The comments, in the order agreed for working through them:
  1. Order of Sections 3 and 4: done (below).
  2. Whether Section 6 (diacritic complexity) stays: the user wants an explanation first.
  3. The Discussion paragraph on comparing scores across studies: Claude's view is that it
     belongs in the Discussion, minus the parts that repeat the Limitations. Also decide there
     where the scoring-alignment limitation lives, because it is not in 7.1 yet.
  4. Paper-wide habits: remove the 19 "Generated by scripts/..." caption lines (user's decision)
     and add a figure/table-to-script index in the repo that Section 9 points to once; trim the
     81 section pointers; use "&" for two authors inside brackets; rewrite code names
     (`load_split`, `no_repeat_ngram_size`) in plain words.
  5. Paragraph rewrites in Sections 3 and 4: the configuration paragraph (3.1), the "51 lines of
     code" sentence, defining NFC, the Ewe 10-epoch paragraph.
  6. Quick fixes: drop Wolf et al. (2020) from the References (no longer cited); the bottom
     half of Table 7 reads as a separate unnumbered table (merge it or number it).
- Done as tracked changes by "Claude" (Option A, the user's choice): 3.5 is now "Scoring and
  metrics" and holds the trimmed metric definitions (old 4.4 removed). Section 4 now runs
  4.1 Data, 4.2 Baselines and calibration, 4.3 Training, 4.4 The joint model. The 511-byte
  limit moved to 3.3, and its counts to 7.1 (61 test sentences: Fon 32, Yoruba 18, Wolof 11,
  from `results/length_cut_effect.json`). Epoch and seed are now explained in 4.2. 4.1 lost
  MAFAND-MT's third description and its early pointer to Table 8. 24 section pointers were
  renumbered, and three of the user's slips fixed ("Unicode is", "is is", "defaults..").
  Checked: Word gives back the previous text once Claude's 78 revisions are rejected, the
  validator passed, the accepted 3.5 matches the approved text, and the previous file is
  backed up. With other authors' revisions pending, the Word check runs one revision at a time
  and took 12 minutes.
- Also done (item 2, user chose to fold): Section 6 (diacritic complexity) is now one closing
  paragraph of 5.7, with the analysis labelled as added after the results and the point that
  complex marks and small training sets cannot be told apart with five languages. Its
  definitions, Table 9 (now Table G1), the correlation paragraph, Figure 7 (now Figure G1) and the
  Igbo detail moved to a new Appendix G. Sections 7 to 9 are now 6 to 8, with 13 pointers updated,
  including 8.1's "Figures 1 to 6 and G1" and "(Tables 2 and G1)". Word's check passed (text
  identical once Claude's changes are rejected; headings in order; tables and pictures as
  expected). The docx validator flagged one intended difference: "(Section 7.1)" was changed to
  "(Section 6.1)" inside Claude's own still-pending 3.3 paragraph, so that paragraph no longer
  matches its earlier wording. When the repo copy is updated, `make_paper_figures.py` and
  `make_paper_tables.py` need the new numbers (Figure G1, Table G1).
- Comments still open after these two rounds: item 3 (Discussion paragraph), item 4 (caption
  script lines, section pointers, "&", code names), item 5 (3.1 configuration paragraph,
  "51 lines", NFC, Ewe 10 epochs), and item 6 (Wolf et al. reference, Table 7's bottom half).
- Items 3 to 6 done in one Word write (2026-10-27/28), as tracked changes by "Claude":
  - The user's own 16 tracked edits and 105 formatting changes were still pending, although they
    meant to accept them first; at their request (they asked for their edits to be accepted before
    the write) Claude accepted exactly those in the copy before writing.
  - Item 3: the Discussion paragraph on comparing scores stays in the Discussion, reworded to lead
    with the 5.5 finding; its inflated-DER sentence became two sentences in 6.1 Limitations; the
    large-language-model paragraph points to 6.1; Future work points to 6.1.
  - Item 4: all 19 "Generated by scripts/..." caption sentences and 10 other file names removed;
    8.1 now names `PAPER_SOURCES.md` (new, repo root, uncommitted) instead of listing results
    files; the Introduction's roadmap paragraph and 16 other section pointers removed (74 -> 50
    left, appendices included); "&" inside brackets; `no_repeat_ngram_size=3` put into words.
  - Item 5: 3.1 configuration paragraph (training does not read the files yet), data-loader
    paragraph without `load_split` (version A), the 51-lines sentence moved to 5.6, NFC defined
    before use in 3.2, the Ewe 10-epoch paragraph rewritten (numbers rechecked against
    `results/mafand_diacritic_coverage.json`).
  - Item 6: Wolf et al. (2020) removed from the References; Table 7's two halves merged into one
    table with a bold sub-heading row.
  - Checks: Word gives back the previous text once Claude's changes are rejected; 19 tables and
    17 pictures once accepted; all 21 comments kept; a separate reject check agreed. The docx
    validator still flags the places where Claude edited its own earlier pending insertions
    (expected).
- Still to sync later: `PAPER_DRAFT.md`, `make_paper_tables.py`/`make_paper_figures.py`
  captions and numbering (Table G1, Figure G1, merged Table 7) from the Word file. The References
  list still holds a "Verification note" line that must not go to the journal. Next: References
  check, then Appendices B to F.

## 59. 2026-10-28: plain-English read-aloud pass of the paper (Word)

- The user accepted all earlier changes and left three new comments: Section 3.1 read as
  "mumbling" (a configuration paragraph that switched topic to run scripts and the LLM
  baseline) and 3.5's "the metrics line up the output with the reference by their letters" meant
  nothing to them. Locked copy of that state:
  `build/locked/AfriNorm_paper_2026-10-28_0037_after-comment-round-1.docx`.
- New working rule from the user (their professor's method): for each paragraph, write two or
  three plain pointers of what it must say, then turn them into simple professional English, and
  reread as if aloud; anything a reader must squint at is rewritten. Readers include linguists and
  general researchers.
- Applied as tracked changes by "Claude" in one write (71 edits): 3.1 rewritten as three
  paragraphs (configuration file, data loader, run script; the run script now carries the caveat
  that training options live there, not in the configuration file); 3.5's matching paragraph
  rewritten; then a sentence-by-sentence pass of the Abstract, Introduction, Related Work, Methods,
  Results, Discussion, Conclusion and 8.1 (jargon such as "pretrained", "core code", "used as
  released", "full-precision", "committed scripts" replaced; "lines up" replaced by "matches"; the
  gap sentence now reads the same in the Abstract, Introduction, Related Work and Discussion).
- The Abstract was over the journal's 150-250-word limit (LRE). The user chose option B: the
  large-language-model finding was dropped from the Abstract (kept in the body), "(NLP)" and the
  release sentence removed, and the limits joined; it is now 249 words.
- Checks: Word gives back the previous text once Claude's changes are rejected; validator passed;
  all 70 new texts present; 5 comments kept. Still open: the References check (including the
  "Verification note" line in the reference list) and Appendices B to F, which this pass did not
  cover; Appendix A still says "128 subword tokens".

## 60. 2026-10-28: first full draft locked

- The user read the Word file, accepted or rejected the read-aloud changes, and called it "a great
  first draft". Word reported the file saved, with no tracked changes left and one comment open:
  the user's older C30 in the Discussion, on whether papers point to their own sections this
  way. The pointers were already cut from 74 to 50 in round 1; the comment stays for the user.
- Locked copy, read-only: `build/locked/AfriNorm_paper_2026-10-28_1350_first-draft.docx`
  (SHA-256 `48fbca6eb76ff76716e64eec4012bca2f271de137de49ffa5a5779ff7b3f3539`, also in
  `build/locked/SHA256SUMS.txt`). It is byte-identical to the working file as saved at 13:50.
  The working file has Word's AutoSave on, so any later edit changes the working file only.
- Check the locked copies with `sha256sum -c locked/SHA256SUMS.txt` from `build/`. The first
  line of that file is the working file's hash at the first lock (2026-10-27), so it is
  expected to fail now; the three `locked/` lines must pass.
- `build/` is gitignored, so the Word file itself is not in git; this entry and the hash are the
  committed record. OneDrive keeps the folder backed up.
- Still open, unchanged from entry 59: the References check, Appendices B to F, and syncing the
  Word text back into `PAPER_DRAFT.md` and the table and figure scripts.
- Later on 2026-10-28 the user asked for the branch to be pushed so the work is kept off the
  laptop. `paper/figure-fixes` was pushed to the private GitHub repo as a new branch; no other
  branch was changed. The Word file is not in git; it stays in the user's OneDrive.

## 61. 2026-10-28: reference check (FastTrack audit), parked at the user's request

- All 31 references were looked up. 30 matched their live records (Crossref, or OpenAlex for the
  arXiv preprints); every in-text citation has a list entry and every entry is cited. The user
  has checked the references many times and asked to move on, so only these remain, for later:
  - Remove the "Verification note" paragraph at the top of the reference list.
  - The list is not alphabetical: Janssen, De Pauw, Grattafiori, Huang, Gali and Jimoh are out
    of place, and Ansary sits between Popović and Scannell.
  - Malema et al. (2022, Northern Sotho, IJCL): no record found (Crossref, FastTrack title and
    author searches, two web searches). The three authors' registered papers are all on
    Setswana, so the title and language are worth confirming against the publisher page.
  - Papineni et al.: Crossref dates it 2001; the list keeps 2002, the year of the ACL meeting.
  - Wording leads from abstracts (not errors): Siminyu et al. is cited as interviewees asking
    for shared goals, while the abstract states shared goals as the authors' own aim; Malik et
    al. call their rule "skeleton-preserving inference", not "skeleton projection"; the Llama 3
    paper does not name Llama 3.3. Seven sources had no abstract in the index (Abubakar, Adelani,
    Chen, Gorman, De Pauw, Nekoto, Scannell), so their claims rest on the full text.
- The old worry that the Cohen and Pinter DOI pointed to the proceedings volume is resolved: the
  DOI in the list (10.63317/3h3xz49xwjwv) is the paper's own; the volume has a different DOI.
- Table 6's "Published" column matches all six numbers in Ayoola and Olukanmi's abstract.

## 62. 2026-10-28: Appendices B to F rewritten in plain English (Word)

- After the lock, the user resolved the last comment (C30); the text was unchanged.
- Two approved batches went into the Word file as Claude's tracked changes (15 edits): the
  Section 4.2 slip ("could not confirm the limit that the published study used"), Appendix A's
  "at most 128 tokens", and pointers-first rewrites of the Appendix B to F paragraphs, captions
  and the C, D and E headings. Appendix D's table had no caption; it is now Table D1.
- Appendix F's robustness sentence now says what holds: with punctuation removed and text
  lower-cased, the several-spelling group still carries most word errors (rechecked from the
  seed 45/46 predictions: 72% for Ghomálá', 79% for Fon). The recheck gives unseen shares of
  13.5% and 10.3% against the 13.6% and 10.4% in the text (a different punctuation list); add
  the check to scripts/error_analysis.py when syncing, so the number has a script behind it.
- The Appendix B to F paragraphs were justified (untracked alignment). Checks: rejecting
  Claude's changes gives back the previous text in Word and in the XML; validator passed; all 15
  approved texts present. Backup: scratchpad backup/..._before-appendices-BF.docx.
- Next: the user reads and accepts the changes; then sync the Word text into PAPER_DRAFT.md and
  the table and figure scripts.

## 63. 2026-10-28: decisions before sending the draft to a colleague for review

- **Decision (user, 2026-10-28):** the Section 8.1 placeholders ([ACE organisation],
  [repository URL], [collection URL]) stay as placeholders in the review copy. They are filled in
  after the colleague's review, together with the repository and model release.
- Also deferred until after the review, by the user: journal formatting ("Fig." captions, a
  Declarations section, length), the 8.3 ethics-exemption question, Appendix A's GPU and vLLM
  versions, and the repository steps (syncing the Word text, server models, GitHub push).
- To do now: remove the "Verification note" from the reference list, sort the list
  alphabetically, and settle Malema et al. (2022): search once more (Chrome, Consensus); if
  nothing is found, drop it (the user's instruction).
- Malema et al. (2022) is real: Consensus holds the paper, and the publisher's record (CSC Journals,
  manuscript IJCL-133, read from Google's results because the site showed a bot check) gives
  International Journal of Computational Linguistics (IJCL) 13(4), 78–85, by Malema, Motlhanka and
  Okgetheng. The entry was completed with the pages and the publisher's link, not dropped.
- Written as Claude's tracked changes (checks passed): the "Verification note" removed, the Malema
  entry completed, and Ansary, De Pauw, Gali and Janssen moved so the list is alphabetical.
- The user will share the draft on Google Drive with named colleagues (upload the .docx unconverted,
  colleagues use Suggesting mode or comments, so their edits come back as tracked changes).

## 64. 2026-10-28: first draft sent out for review (snapshot)

- The user uploaded the paper to Google Drive for colleagues to review and declared this the
  first-draft review point: no more changes until the reviews come back.
- Locked, read-only, SHA-256 in build/locked/SHA256SUMS.txt:
  - `AfriNorm_paper_2026-10-28_1727_first-draft-sent-for-review.docx` (81a59227...): the working
    file as it stood. It carries Claude's reference fixes as unaccepted tracked changes (working
    note removed, Malema completed, list alphabetical); everything else is accepted, no comments.
  - `AfriNorm_paper_2026-10-28_1715_accepted-before-reference-fixes.docx`: the user's fully
    accepted version just before those fixes. The upload happened around the time of the fixes,
    so the Drive copy is one of these two. In Drive, the reference list tells them apart: the
    1715 copy opens with a plain "Verification note" paragraph; the 1727 copy shows it as a
    suggested deletion.
- When comments come back: download the reviewed file from Drive as .docx (File > Download >
  Microsoft Word), save it under build/reviews/ without overwriting anything, and compare it
  against the matching locked copy. Colleagues were asked to use Suggesting mode or comments, so
  their edits arrive as tracked changes and Word comments.
- Still deferred until after the review (entry 63): the 8.1 placeholders, journal formatting,
  the 8.3 ethics question, Appendix A's GPU and vLLM versions, syncing the Word text into the
  repository, the server models and the GitHub push.

## 65. 2026-12-08: shorter README, training-script fix, docs site live, repos moved to D:

Claude (Claude Code). Snapshot of where things stand.

- **Repos moved out of OneDrive** at the user's request. Everything now lives in
  `D:\GitHub Repos\AfriNorm\`:
  - `afrinorm\`: this repository (was `C:\Users\ic\OneDrive\Desktop\AfriNorm`), copied whole,
    including the gitignored `build\` folder with the paper's Word files and locked copies.
  - `afrinorm-worktrees\`: the linked worktrees, kept beside it so `../afrinorm-worktrees/`
    still works. `git worktree repair` re-pointed all three; each was clean after the copy.
    `codex-t4-skeleton-projection` is an untracked leftover folder, moved as it was.
  - `afrinorm-docs\`: the new documentation repository (below).
  - The `.venv` moved with it: the editable install, the 47 console launchers and the activate
    scripts were re-pointed to the new path; 47 tests passed from the new location.
  - Not moved: `afrinorm-gpu-mailbox` (copies exist in `D:\GitHub Repos` and on the OneDrive
    desktop), `afrinorm_local_runs` and the Kaggle folders.
- **README shortened** on branch `docs/readme-slim` (pushed, not merged into `development`):
  install, train, restore, score, add a language. Detail moved to `docs/ADD_A_LANGUAGE.md` and a
  new "Installing", "Status and roadmap" part of `docs/DEVELOPMENT.md`. Reviewed (two axes plus a
  manual security check). The same branch has its own top-of-file handoff note for this work.
- **Code fix on that branch:** `scripts/train_byt5.py` now picks the checkpoint by validation
  CER (as published) instead of loss; `--select-by {cer,der,loss}`. New test
  `tests/test_train_byt5_script.py` failed before the fix and passes after; the full suite
  passed (265 passed, 2 skipped).
- **Documentation site live** at https://atwine.github.io/afrinorm-docs/ (repo
  `atwine/afrinorm-docs`, PR #1 merged by the user). Design A ("logo colours") out of seven
  directions in the Paper file "AfriNorm docs site - design options". Three reader paths,
  macOS/Linux and Windows command tabs, one page per language, results, trials and lessons, the
  paper citation marked "under review". Search works on the live site; all 25 sitemap pages load.
  No visitor analytics: the user follows GitHub's numbers for this repository instead.
- **Decisions still with the user:**
  - Author list: the docs site cites the paper's seven authors; `CITATION.cff` here lists six,
    in another order, without Kintu Timothy, and with the older title. Fix whichever is wrong.
  - Whether to skip the full security audit for the static docs site.
  - Merging `docs/readme-slim` into `development`.
- **Unchanged:** the paper is still out for review (entry 64); no paper edits were made.
- **Gotcha:** `gpu-runs` is 1 commit ahead of and 5 behind GitHub, as it was before the move.
