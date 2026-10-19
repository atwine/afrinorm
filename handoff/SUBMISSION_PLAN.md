# Submission plan (2026-10-19)

All experiments are finished. What remains is writing, checking and submitting. This file is the
single list to work through. Tick items as they land, and keep detail in the linked files:
- `handoff/PENDING_PAPER_EDITS.md`: edits drafted before the last runs.
- `handoff/POSITIONING_NOTES_2026-10-18.md`: the field's debate, three angles, venues.
- `results/README.md`: what each results file is.

## 1. Where we are

| Area | State |
|---|---|
| Experiments | All done. GPU 20.5 h on kla-ac-gpu-02 (jobs 0001-0012) plus the laptop CPU runs of 2026-10-15/16. |
| Results | In `results/`, each GPU job with `PROVENANCE.json`. Summaries come from tested scripts. Pushed to `development`. |
| Paper | `PAPER_DRAFT.md` still describes the 3-seed, per-language-only study. Nothing since 2026-10-15 has been applied. |
| Code | Reviewed and tested. The runner and training scripts are on `gpu-approved` (8077dc0). The analysis scripts are on `development`. |
| Open GitHub issues | #12, #14-#27. Most of them are now answered by results (see section 5). |

## 2. Results the paper must carry

| Result | Source file | Headline |
|---|---|---|
| Five seeds, per-language ByT5-small | `train_5seed.json` | ibo 0.0602 ± 0.0030 < wol 0.0866 ± 0.0029 < yor 0.0946 ± 0.0014 < fon 0.330 ± 0.003 < bbj 0.387 ± 0.008. The ranking is the same in all 5 seeds. |
| Joint model, one model for all five | `extra_runs_summary.json` | Lower DER in 14 of 15 language-seed pairs, mean -5.1%. wol improves most (-14%), fon and bbj by about 3%. Same ranking. p = 0.0001 over the pairs, but 0.25 with the seed as the unit (n=3). |
| ByT5-base on yor | `extra_runs_summary.json` | DER 0.0890 ± 0.0008 against 0.0946 ± 0.0014. Every base seed beats every small seed. The ranking is unchanged. |
| BiLSTM-CRF, 3 seeds × 5 languages | `bilstm_crf_baseline_3seed.json` | It beats ByT5 on fon in every seed (0.305 against 0.330; the joint ByT5 reaches 0.319). Its ibo and bbj results vary widely across seeds. |
| Zero-shot Llama 3.3 70B | `zeroshot_llm/` | Loses on every language (DER 0.39-0.89). |
| Calibration and NFD check | `reproduce_ayoola_yad*.json` | Word-level metrics agree within 10%. The NFD hypothesis for the CER gap is ruled out. |
| Projection on/off | `projection_on_off.json` | Projection never hurts once the U+00A0 artifact is removed, and helps fon, wol and yor. |
| Error analysis, bbj and fon | `error_analysis.json` | Errors fall on words with several spellings, and the model falls back on the majority spelling. A third of their ambiguous words need another spelling (8% for ibo and wol). The errors are tone confusions. |
| Ewe | `train_ext*.json`, `gpu/0003`, `gpu/0006-0007` | 10 epochs over 3 seeds: DER 0.645 ± 0.075. Ablation at one seed: loss-selected 5 epochs 0.870, CER-selected 5 epochs 0.761, CER-selected 10 epochs 0.634. |
| Complexity (§6) | `train_5seed.json` | Unchanged: DSS ρ 0.8 (p 0.133), DTS 0.7 (p 0.233), RS and density 0.5 (p 0.45). |

## 3. Discrepancies: what the draft says now that is wrong or out of date

| # | Where | Draft says | Results say |
|---|---|---|---|
| D1 | Abstract, §1, §4.4, §5.1, Table 2, Appendix B, Figure 3, §8 | Three seeds; "no seed SD exceeded 0.004" | Five seeds. bbj's SD is 0.0079, so the 0.004 claim is now false. |
| D2 | Abstract, §1 l.80, §3 | ByT5 "fine-tuned separately for each language" | One joint model does as well or better. Its framing depends on decision Q1. |
| D3 | §5.4, abstract, §8 | Ewe "0.634 in a single seed"; the ablation is future work | Three seeds, 0.645 ± 0.075. The ablation is done. |
| D4 | §5.2, Table 3, Figure 4 | BiLSTM-CRF single run, "nearly ties on ibo" | Three seeds on all 5 languages. ibo is not a tie (0.079 ± 0.022). BiLSTM-CRF wins on fon. |
| D5 | §5.3, Table 4 | NFD "most likely cause", "most useful follow-up" | Tested and ruled out. |
| D6 | Table 2 CER column (bbj, slightly wol) | Raw CER | Inflated by U+00A0 in the references (bbj 0.126 raw against 0.086 collapsed). Add a note (user decision, 2026-10-18). |
| D7 | §6 | (Also: credit Chen et al. 2024's complexity metrics as prior work.) Cohen & Pinter's framework "intended as pre-registered"; "strongest predictor" | Their abstract says neither. See PENDING 1b and section 2. |
| D8 | §7 future-work list | Joint model, matched-seed BiLSTM, Ewe ablation and ByT5-base are future work | All four are done. Rewrite the list. |
| D9 | §5.2 | "Yorùbá best-represented in web-scale data" | No source. Cite one or cut it. |
| D10 | §9.1 | Checkpoints "planned"; code availability while the repo is private | Depends on decisions Q5 and Q6. |
| D11 | §9.4, Appendix A | Compute without the server runs | Add 20.5 GPU hours and the CPU runs (decision Q8 on how to report CPU time). |
| D12 | §5.1 l.356 | "Identical across all three seeds" | Check again against five seeds and the BiLSTM-CRF SVR. |
| D13 | References | Audit fixes not applied: Ayoola's first name, Ansary et al. 2024, Túbọ̀sún, Stankevičius, Adelani DOIs, Malema byline | DONE 2026-10-19. Coto-Solano is LREC 2026, pp. 3470-3483 (Crossref), so 2026 stands. Open: Malema pages, Aremu/Anuoluwapo order. |
| D14 | Title, keywords | "Config-driven toolkit" | May no longer be the main story (Q1). |

## 4. Step-by-step plan

Effort is rough focused time. The order puts each decision before the work that depends on it.

### Step 0. Decisions (questions Q1-Q9 below), about 30 min, user

### Step 1. Two papers to read before claiming anything new (about 1 h)
- Chen, Adebara & Abdul-Mageed (2024): did they train one model across languages, on which
  data, and how did they evaluate? This decides how boldly the joint result can be stated.
- Gorman & Pinter (2025), "Don't Touch My Diacritics": the normalisation angle.
- Optional: Ojo (2026), "Evaluation Mirage"; the ÌròyìnSpeech corpus (Túbọ̀sún et al.).

### Step 2. Tables from results, never typed by hand: DONE 2026-10-19
`scripts/make_paper_tables.py` writes 11 tables to `paper_tables/`. The drift test in
`tests/test_paper_tables.py` fails if a committed table no longer matches `results/`.
Rounding is half up (0.3485 → 0.349), as in the sources. Copy tables from `paper_tables/` in
Steps 3-4; never retype them.
- One script, `scripts/make_paper_tables.py`, writes every table as Markdown from `results/`:
  - Table 2 (5 seeds)
  - Table 3 (BiLSTM-CRF 3-seed, zero-shot LLM, ByT5)
  - the new joint-model table
  - the Ewe table
  - Appendix B (all metrics)
- A test compares the tables in the draft with the script's output, so no number drifts.

### Step 3. Results sections (about 3 h). In progress
Section 5 order, approved 2026-10-19:
- 5.1 Per-language benchmark: **applied 2026-10-19**
- 5.2 One model for all five languages (joint model and the ByT5-base check): **applied 2026-10-19**
- 5.3 Comparison to baselines (with the joint column): **applied 2026-10-19**
- 5.4 Calibration: **applied 2026-10-19** (NFD ruled out)
- 5.5 Language extension (Ewe)
- 5.6 Where the errors come from (#20)

Each subsection is shown to the user before it changes `PAPER_DRAFT.md`. Earlier notes:
- §5.1 at five seeds (PENDING 1a, redone with 5 seeds), the bbj SD and the NBSP note.
- §5.2: BiLSTM-CRF at three seeds (fon win, ibo no tie), the LLM-versus-specialist debate (Toyin,
  Ayoola, Gali, Coto-Solano), and a source for Yorùbá's web data or a cut.
- §5.3: NFD ruled out.
- §5.4 Ewe: three seeds and the ablation.
- New §5.5: error analysis (#20).
- New §5.6 or a headline section: joint model (#25) and ByT5-base. Its place depends on Q1.
- New appendix: projection on/off (#21).

### Step 4. Methods (about 1 h)
- §4.4: five seeds.
- New subsection: how the joint model is trained (tag, pooling, per-language mean CER selection).
- A sentence on ByT5-base.
- Appendix A hyperparameters.

### Step 5. Discussion, limitations and future work (about 1 h)
- §7: rewrite the future-work list (D8).
- Add limitations: the p-value unit for the joint model, Ewe's variance, the synthetic benchmark,
  no human evaluation.

### Step 6. Front end, written last so it matches the results (about 2 h)
- Abstract, §1 contributions and §2 related work, framed by the chosen angle (Q1) and Step 1.
- §8 conclusion, title and keywords.

### Step 7. Figures (about 3 h). DECIDED 2026-10-19: six figures, all generated from code
1. How AfriNorm works: a workflow diagram, generated by a script (the user chose code over a
   hand design).
2. Main result: DER per language with the five seed dots.
3. One model against five: joint against separate, per language and seed (new).
4. Baselines: ByT5, BiLSTM-CRF and zero-shot LLM.
5. Where the errors are: bbj and fon by word group (new).
6. Complexity against DER.

The old "diacritic coverage by corpus" figure becomes a small table.

Earlier wording of this step:
- One plotting script, built from `results/` with the dataviz rules.
- Figure 3 at five seeds; Figure 4 with BiLSTM-CRF at three seeds; possibly a new joint-model figure.

### Step 8. Checks, with the standard writing tools (about 2 h)
- FastTrack reference audit over the whole bibliography (D13, plus the new citations).
- paper-writing-coach pass on every rewritten section; claims list for the abstract and
  introduction.
- FastTrack duplication test on the final gap statement; publishability check for the target venue.
- paper-review-coach pre-submission checklist.

### Step 9. Release and submission (about 2 h plus the journal's own forms)
- Strip the drafting scaffolding (#16) and fill in the front matter (authors, affiliations, funding,
  conflicts, contributions, ethics).
- Format to the venue's template and length limits.
- Release the public artifacts (#26). Under option D this is part of the result, not housekeeping:
  - The public repo, with a quick-start (install, then restore text in one command).
  - The joint model on HuggingFace, with a model card.
  - A small demo page: paste text, see it restored.
  - An "add your language" guide.
  - CITATION.cff and a tagged release.
  - Decide how the checkpoints leave the server.
- Final read, then submit.

Total: about 2 working days of focused work after the decisions, plus the journal's own forms.

## 5. Questions to settle (one at a time)

- **Q1. Angle and headline: DECIDED 2026-10-19, option D, "a working system".**
  - Headline: an open system. One released joint model restores diacritics in five African
    languages, and the toolkit adds more languages through configuration.
  - The evidence: it beats a 70B LLM, beats the per-language models, holds over five seeds,
    and the error analysis shows why the hard languages stay hard.
  - Angles A and C become the supporting evidence.
  - The alignment check (duplication test, debate, citations) is in
    `POSITIONING_NOTES_2026-10-18.md`.
- **Q2. Target venue: DECIDED 2026-10-19, Language Resources and Evaluation (Springer).**
  - It welcomes tools and resources backed by evaluation, and it is the LREC community's journal.
  - To check in Step 9: the length limit, the template, the data-availability and code
    statements, and whether to pay for the open-access option.
- **Q3. Title: DECIDED 2026-10-19.** "AfriNorm: An Open, Extensible System for Diacritic
  Restoration in African Languages".
- **Q4. Few-shot LLM (#24): DECIDED 2026-10-19, drop it.** State in §7 that only zero-shot was
  tested and that few-shot is future work (citing Toyin et al. 2026). Close #24 with that note.
  Run it only if a reviewer asks.
- **Q5. Code availability: DECIDED 2026-10-19, a clean public release.**
  - Publish a fresh public repo as a single clean snapshot: the package, scripts, tests,
    results, docs and quick-start.
  - Leave out the internal handoff and agent notes, and redact the server name and username
    from the logs and PROVENANCE files.
  - `atwine/afrinorm` stays private as the working repo.
  - Owner: **an ACE organisation** on GitHub and on HuggingFace. The user creates the orgs or
    gives their names.
- **Q6. HuggingFace release: DECIDED 2026-10-19.**
  - Release all 3 joint models and the 10 per-language models as one public collection,
    under Apache-2.0 (AfriADR's dataset card states Apache-2.0), crediting AfriADR.
  - One joint model is marked as the default, chosen by **validation** score, never test.
  - Ewe models are not released: none were kept, and MAFAND-MT is CC BY-NC.
- **Q7. Authors and front matter.** Names, affiliations, funding, conflicts, contributions, and the
  ethics determination.
- **Q8. CPU compute: DECIDED 2026-10-19.** Report the recorded total with one sentence saying that
  wall-clock time varied with laptop load. GPU: 20.5 h on one A100.
- **Q9. Server cleanup: DECIDED 2026-10-19.** Keep the runner idle until the HuggingFace upload is
  done and verified. Then stop it and delete the checkpoints.

## 6. GitHub issues to close once the paper text lands

#17 (NFD), #18 and #15 (BiLSTM-CRF), #19 (Ewe ablation), #20 (error analysis), #21 (projection),
#23 (seeds 45-46), #25 (joint model). #24 depends on Q4. #22, #16, #26, #27 and #14 are done in
Steps 7 and 9. #12 (pre-registered prediction) stays as future work.
