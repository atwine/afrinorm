# Paper revision plan — journal submission

Source: Devin's journal-reviewer audit of `PAPER_DRAFT.md` on 2026-09-15 (HANDOFF entry 23).
Target changed from AfricaNLP workshop to a **journal** (arXiv preprint still planned).
Audit score at that point: **68/100** against a journal bar; writing-only fixes (P0-P3 below,
marked done) were applied the same day. Estimated after P1+P2 land: ~85. After P3: ~90.

Each item below is self-contained: what a reviewer will say, what to do, which files, how
to verify. Work them top to bottom; P1 items are cheapest per point of score.

Status values: `todo` · `in progress` · `done` · `blocked (user)`.

**2026-10-15 correction:** no T9 checkpoint or per-sentence prediction was kept
(`scripts/_server_run_harness.py` deletes each checkpoint after scoring). P2.1 and the
skeleton-projection half of P2.2 therefore need retraining, not rescoring, and P3.4's
HuggingFace checkpoints need retraining too. See `START_HERE.md` section 6.

---

## P0 — Blockers (must be resolved before any submission)

### ~~P0.1 — Unverified citation: Malema et al. (2022), Northern Sotho~~ — `done` (Claude, 2026-09-15)
Confirmed via Consensus + WebSearch, cross-checked against the paper's own abstract, the
authors' DBLP/ACL Anthology profiles, and their prior co-authored Setswana NLP work: "Automatic
Diacritic Restoration for Northern Sotho," *International Journal of Computational Linguistics*
13(4), 2022, by Gabofetswe Alafang Malema, Moffat Motlhanka, and Boago Okgetheng (University of
Botswana). BibTeX entry updated (`@misc` → `@article`, full author list, journal/volume/number).
One residual gap: exact page range not confirmed (publisher site blocks automated fetches) —
`pages` field intentionally omitted rather than guessed; fill it in from the publisher page
directly before final submission. `grep -n "???" PAPER_DRAFT.md` now returns nothing.

### P0.2 — Strip drafting scaffolding — `todo` (do last, at submission prep) — [Issue #16](https://github.com/atwine/afrinorm/issues/16)
- **Where:** lines 1-5 (working-draft header), the "Verification note" paragraph at the top of
  References, the `[PLACEHOLDER]` authors/affiliations block.
- **Do:** remove header + verification note (move the note's content to a commit message);
  fill in authors. Do this only when actually converting to the journal template — the
  scaffolding is useful while drafting continues.

### ~~P0.3 — 37% arithmetic error in §5.4~~ — `done` (Devin, 2026-09-15)
Was "37% relative improvement over the first pass"; (0.870−0.634)/0.870 = 27%. Now states
both numbers with the correct reference point, and shows the 8.7-epoch derivation as a formula.

---

## P1 — Major, no GPU needed (writing + CPU-only experiments)

### ~~P1.1 — §5.3 calibration argument did not hold~~ — `done` (Devin, 2026-09-15)
CER divergence was attributed to "DER has no standard definition", which only covers DER.
Rewritten as "Partial calibration check": reports the 0.451 skeleton violation rate from
`results/reproduce_ayoola_yad.json`, separates the DER (definitional) and CER (unexplained)
disagreements, and states the NFC-vs-NFD hypothesis as testable. **Follow-up is P1.2.**

### P1.2 — Test the NFD hypothesis for the CER gap — `todo` — [Issue #17](https://github.com/atwine/afrinorm/issues/17)
- **Reviewer says:** "You hypothesize NFD counting explains a 3x CER gap. Test it."
- **Do:** rescore the existing `Davlan/mT5_base_yoruba_adr` predictions with CER computed on
  NFD-normalized strings instead of NFC. No inference needed if predictions were saved; if
  not, re-run `scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py` locally (~90 min
  CPU per T8c-devin's report). Add a `--normalization {nfc,nfd}` flag or a tiny one-off script.
- **Outcome A (NFD ≈ 0.349):** hypothesis confirmed; update §5.3 to state it as a finding and
  add one row to Table 4. Also check DER under the same change.
- **Outcome B (NFD ≠ 0.349):** hypothesis ruled out; update §5.3 to say so and leave the gap
  as an honest open question. Either outcome is publishable; silence is not.
- **Files:** `scripts/kaggle/reproduce_ayoola_yad/`, `results/reproduce_ayoola_yad.json`,
  `PAPER_DRAFT.md` §5.3.

### ~~P1.3 — Harness limitation undisclosed in paper~~ — `done` (Devin, 2026-09-15)
`metrics.py:25-32` cascade limitation and `skeleton_violation_rate` now described in §4.3;
SVR column added to Table 2; wol/yor non-zero SVR explained (U+2026 vs `...` reference
artifact, per `VALIDATION.md:146`); §4.4 notes selection-CER is computed pre-projection.

### ~~P1.4 — Complexity caveats undisclosed~~ — `done` (Devin, 2026-09-15)
Retrospective caveat moved to top of §6; `complexity.py:38-47` aggregation-is-our-own-
interpretation caveat added; exact two-sided permutation p-values added (DSS 0.13, DTS 0.23,
RS/density 0.45 — computed with `afrinorm.eval.complexity.spearman_correlation` over all 120
permutations). Also corrected the RS definition in the prose to match the code
(H(rune | base), not "entropy of the base letter distribution alone").

### ~~P1.5 — Overclaims~~ — `done` (Devin, 2026-09-15)
Abstract "every language" → "every African language"; Intro dropped "normalizes orthographic
variation" (nothing evaluates it) and "directly comparable to prior published numbers"
(contradicted by §5.3); "nine metrics" → "nine reported, eight independent"; LLM baseline now
states AWQ-INT4 quantization, default decoding params, single zero-shot prompt, no in-context
examples; dropped "zero API cost"; "directly answering an unsettled question" softened to
"beats a straightforward zero-shot use"; Ewe gain no longer attributed to selection alone.

### P1.6 — BiLSTM-CRF baseline is single-seed vs. 3-seed main result — `todo` — [Issue #18](https://github.com/atwine/afrinorm/issues/18)
- **Reviewer says:** "The `ibo` near-tie (0.0649 vs 0.0596±0.0015) is a headline finding and
  you can't tell whether it's inside the baseline's seed variance."
- **Do:** run `src/afrinorm/baselines/bilstm_crf.py` on `ibo` and `yor` with seeds 42, 43, 44.
  CPU is fine: ~71 min (`ibo`) / ~61 min (`yor`) per run per `bilstm_crf_baseline.json._meta`,
  so ~6.5 h total — overnight. Check the script accepts a `--seed` arg; add one if not.
- **Report:** mean ± std into a new `results/bilstm_crf_baseline_3seed.json` (keep the old file);
  update Table 3 to show ± for the baseline; add a Welch t-test (scipy not installed in
  `.venv` — either add it or compute by hand, n=3 each) and state the p-value in §5.2.
- **Files:** `src/afrinorm/baselines/bilstm_crf.py`, `scripts/` (whichever wrapper ran T8a —
  see `handoff/tasks/t8a-bilstm-crf-baseline.md`), `results/`, `PAPER_DRAFT.md` §5.2 + §9.

### ~~P1.7 — Hyperparameter table~~ — `done` (Claude, 2026-09-15)
Added as Appendix A: model, max_length (512, confirmed un-overridden for every T9 language --
the 256/512 split only applies to `rescore_no_ngram.json`, a different run), epochs, batch size
(8/8, confirmed via `train_3seed_server.py` defaults), LR, optimizer/schedule (HF
`Seq2SeqTrainingArguments` defaults, confirmed un-overridden: `adamw_torch`, linear, no warmup,
no weight decay), precision, seeds, hardware (2x A100 80GB per HANDOFF entry 21), version pins
from `scripts/server_requirements_pin.txt`, and per-language wall-clock from
`train_3seed.json`'s `elapsed_minutes` (`bbj` 15.7 min avg -- `yor` 56.3 min avg).

### P1.8 — Ewe ablation is confounded — `todo` (needs ~20 min GPU; else writing-only fallback) — [Issue #19](https://github.com/atwine/afrinorm/issues/19)
- **Reviewer says:** "You changed checkpoint selection AND epochs at once, then attributed the
  gain." §5.4 and §7 now say this plainly, so the writing fallback is already in place.
- **Do (preferred):** one run of `scripts/train_ext_server.py` for `ewe` with
  `metric_for_best_model="cer"` and **5** epochs (not 10). That yields the 2x2 minus one cell:
  loss/5 = 0.870 (have), cer/10 = 0.634 (have), cer/5 = ?. If cer/5 ≈ 0.634 the selection did
  the work; if ≈ 0.870 the epochs did. Save as `results/train_ext_t14_ablation.json`.
- **Then:** rewrite the Ewe paragraph in §5.4 to attribute correctly; remove the
  "left as future work" sentence in §7.

---

## P2 — Expected at a journal (strengthens acceptance odds)

### P2.1 — Error analysis section (new §5.5) — `todo` — [Issue #20](https://github.com/atwine/afrinorm/issues/20)
- **Reviewer says:** "What actually fails on bbj and fon? Which marks?"
- **Do:** write `scripts/error_analysis.py` that loads test refs + saved predictions (check
  whether T9 saved per-sentence predictions; `train_3seed.json` has only aggregate scores — if
  predictions weren't saved, re-generate from the checkpoint or accept a re-run for `bbj`/`fon`
  only) and produces a per-diacritic-mark confusion table (ref mark → hyp mark, incl. "none").
  Use `afrinorm.eval.metrics._to_letter_units` for decomposition so the analysis matches the
  harness. Report the top confusions for `bbj` and `fon` plus 3-4 qualitative examples.
- **Files:** new `scripts/error_analysis.py`, new `results/error_analysis.json`,
  `PAPER_DRAFT.md` new §5.5.

### P2.2 — Report the ablations that already exist — `in progress` (NFC half done, Claude, 2026-09-15)
- ~~**NFC normalization on/off (`bbj`):**~~ `done`. Added as Appendix D, referenced from a new
  sentence in §3; flagged there as predating the multi-seed protocol so its absolute DER isn't
  confused with Table 2's final `bbj` number.
- **Skeleton projection on/off:** still `todo` ([Issue #21](https://github.com/atwine/afrinorm/issues/21)) — rescoring-only, no training. `generate_predictions`
  has `enforce_skeleton`; if T9 predictions were saved, rescore with projection disabled;
  otherwise regenerate from one seed's checkpoint. Report DER + SVR with/without for all 5
  languages.
- **Files:** `PAPER_DRAFT.md` Appendix D (done), `results/` (skeleton-projection half still open).

### ~~P2.3 — Full-metric appendix table~~ — `done` (Claude, 2026-09-15)
Added as Appendix B: WER, WDER, BLEU, ChrF, diacritic precision (mean ± std, 3-seed) for all 5
languages, transcribed from `results/train_3seed.json`'s `aggregated` block. Recall omitted
(exactly 1-DER, already in Table 2's DER column); DER/CER/F1/SVR were already in Table 2.

### P2.4 — Figures — `todo` (placeholders scaffolded in `PAPER_DRAFT.md`, 2026-09-15) — [Issue #22](https://github.com/atwine/afrinorm/issues/22)
Six figure slots now exist as `[FIGURE PLACEHOLDER — Figure N]` blockquotes in the draft, each
with a drawing spec, data source, and caption draft. Replace each blockquote with the real
figure + caption; delete the blockquote text.
- Fig. 2: pipeline diagram (config YAML → loader `load_split` → NFC → ByT5 → skeleton
  projection → eval harness). Draw in whatever the journal template accepts (TikZ/SVG/PNG).
- Fig. 3: Table 2 as a bar chart with error bars + per-seed dots (matplotlib, `train_3seed.json`).
- Fig. 4 (optional): Table 3 grouped baseline chart (ByT5 vs BiLSTM-CRF vs zero-shot LLM).
- Fig. 5: diacritic-coverage bar chart, 8 languages (AfriADR ~1.0 vs MAFAND-MT `ewe`/`bam`/`twi`).
  `ewe`/`bam`/`twi` fractions: recompute via `diacritic_marks_in_use` (`eval/metrics.py:141`)
  over `mafand_mt.load_split` test splits. NOTE: `inspect_data_quality.py` is AfriADR-only.
- Fig. 6: Table 5 as scatter panels (DSS vs DER at minimum), five ISO-labelled points, NO
  fitted trendline (p-values 0.13-0.45 — a line would overstate).
- **Files:** new `scripts/paper_figures.py`, `docs/figures/`.

### ~~P2.5 — Data availability, licensing, ethics statement~~ — `done` (Codex, 2026-09-15)
Expanded Section 9 with separate data/code availability, licensing, ethics/community
involvement, and compute-footprint subsections. Verified the current upstream terms rather than
inferring them: AfriADR identifies Apache-2.0; MAFAND-MT identifies the dataset as CC BY-NC 4.0
and notes source-specific terms for its French/English news texts. Its repository also contains
unreconciled GPL-3.0 and Apache-2.0 software notices, which the paper reports without guessing
their scope. The paper also records why unlicensed Bamádába data were excluded,
states that no new participants or annotations were involved, discloses the absence of new
community evaluation, and reports 17.3 recorded GPU-hours plus 2.2 CPU-hours as a lower bound.

### ~~P2.6 — Zero-shot prompt in an appendix~~ — `done` (Claude, 2026-09-15)
Copied `PROMPT_TEMPLATE` from `scripts/zeroshot_llm/zeroshot_llm.py` verbatim into Appendix C.

---

## P3 — GPU time; do last

### P3.1 — Seeds 45, 46 for all 5 languages — `todo` — [Issue #23](https://github.com/atwine/afrinorm/issues/23)
- 3 seeds is minimal for a journal; 5 is the norm. `scripts/train_3seed_server.py --seeds 45,46`
  resumes from the existing `results/train_3seed.json`. ~4 GPU-hours on the A100 (sum of
  `elapsed_minutes` for two more seeds). Re-aggregate; Table 2 and Section 6 p-values will
  need updating (recompute with the same permutation method as P1.4).

### P3.2 — Few-shot LLM condition — `todo` — [Issue #24](https://github.com/atwine/afrinorm/issues/24)
- Add a 3-shot variant to `scripts/zeroshot_llm/zeroshot_llm.py` (3 fixed diacritized
  train-set pairs per language in the prompt). Self-hosted vLLM per HANDOFF 21, so no API
  cost; ~1 GPU-day for all 5 languages. Add a column to Table 3. Also record temperature /
  max_tokens explicitly instead of server defaults.

### P3.3 — Joint multilingual model — `todo` (optional; biggest thesis test) — [Issue #25](https://github.com/atwine/afrinorm/issues/25)
- One ByT5-small trained on all 5 languages with a language tag prefix. §7 names this as "the
  most direct next test of the paper's own thesis." If done, it becomes a main-text result;
  if not, §7 already handles it honestly. Estimate ~3-4 GPU-hours per seed.

### P3.4 — Public artifacts — `todo (user decision on timing)` — [Issue #26](https://github.com/atwine/afrinorm/issues/26)
- §9 promises the repo goes public by submission. Also needed: trained checkpoints on
  HuggingFace (one per language, best seed) and `CITATION.cff` finalized. Tracked as T11 in
  `TASKS.md`. Journals increasingly require this *at* submission.

---

## Not yet triaged: 2026-10-01 writing review

`handoff/WRITING_REVIEW_2026-10-01.md` lists 14 further findings about the draft (unsupported
claims, reference-list gaps) and 3 questions for the user. None has an issue yet. Item 1 is
fixed (2026-10-15): Section 5.4 now explains that Bambara's DER of 0.0 is an empty-denominator
default because its test split has no combining marks (`results/mafand_diacritic_coverage.json`).
Triage the rest into issues or direct fixes.

---

## Venue shortlist (from the audit) — [Issue #27](https://github.com/atwine/afrinorm/issues/27)

Language Resources and Evaluation (Springer) · ACM TALLIP · Computer Speech & Language ·
Natural Language Processing Journal (Elsevier; Jimoh et al. 2025 is there). Companion JOSS
paper for the software itself is cheap and gives Contribution 1 its own citable venue.
