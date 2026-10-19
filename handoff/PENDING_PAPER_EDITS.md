# Pending paper edits (parked 2026-10-15)

The user paused work on `PAPER_DRAFT.md` on 2026-10-15 until the remaining experiments have run
(see `handoff/RUN_PLAN.md`). Results may change what the paper says, so nothing below has been
applied. Resume from here once the runs are in.

## 1. Drafted and approved in principle, not applied

### 1a. Section 5.1: replace the seed-variance half of the paragraph (APPLIED 2026-10-19, at five seeds)

Keep the first half of the paragraph (the ellipsis artifact behind the `wol`/`yor` skeleton
violation rates) as it is, ending at "as expected of a data artifact." Replace everything from
"Cross-seed variance is small" to "in this task." with a new paragraph:

> Cross-seed variance is small relative to the differences between languages (Figure 3). The
> largest standard deviation, 0.004 for Fon, is about 80 times smaller than the 0.33 gap between
> Igbo and Ghomálá'. Each of the three seeds, taken alone, yields the same ranking of the five
> languages. Wolof and Yorùbá form the closest pair: across seeds, Wolof scored between 0.082
> and 0.088 and Yorùbá between 0.093 and 0.095. Earlier single runs in this project placed the
> two in the opposite order, with Wolof at 0.150 and Yorùbá at 0.096. Those runs differed from
> the final protocol in more than the seed. Wolof was trained with a maximum sequence length of
> 256 instead of 512, and checkpoints were selected by validation loss instead of CER. The change
> in Wolof, from 0.150 to at most 0.088, lies far outside its spread across seeds. The reversal
> therefore reflects the protocol changes, not seed variation. The three seeds bound the seed
> variation; they do not change the ranking.

Why: the old text called the Wolof/Yorùbá swap evidence that "a single seed is not a reliable
basis" for ranking. The earlier Wolof number came from `max_length=256` and loss-based selection
(`results/rescore_no_ngram.json`; `TrainConfig` default `metric_for_best_model="loss"`, not
overridden in `scripts/kaggle/train/train_all.py`). Every final seed ranks the five languages
identically (`results/train_3seed.json`, seeds 42/43/44). **If seeds 45 and 46 run (#23), redo
the numbers in this paragraph with five seeds.**

### 1b. Section 6: replace the sentence after the p-values

Replace "The *ordering* of the four correlations nonetheless matches … the more reliable signal
to explain." with:

> The *ordering* of the four correlations nonetheless matches Cohen & Pinter's finding that, in
> scripts with several marks, structural complexity is most strongly associated with restoration
> accuracy. With five languages, the correlations also depend heavily on single values. Computed
> on the earlier single-run DERs of Section 5.1, in which Wolof and Yorùbá were in the opposite
> order, they were 0.6 for DSS, 0.4 for DTS and 0.1 for RS and density.

Source for 0.6/0.4/0.1: `COMPLEXITY_PROFILE.md` line 55. "Most strongly associated" follows
Cohen & Pinter's abstract (the draft said "strongest predictor").

### 1c. `COMPLEXITY_PROFILE.md` lines 54-57

Same confounded reading ("consistent with the multi-seed result being the more reliable signal
to explain"). Correct it alongside 1b.

## 1A. Required by the local runs of 2026-10-15/16 (not drafted yet)

Facts only; draft the prose with the paper-writing-coach standard when paper work resumes.

### BiLSTM-CRF, three seeds, all five languages (#18, #15)

Source: `results/bilstm_crf_baseline_3seed.json` (commit `abfefdd`, clean tree; seeds 42-44,
8 epochs). DER mean ± sample std, ByT5 from `results/train_3seed.json`:

| lang | BiLSTM-CRF | ByT5 | BiLSTM-CRF seeds 42 / 43 / 44 |
|---|---|---|---|
| ibo | 0.0789 ± 0.0224 | 0.0596 ± 0.0015 | 0.0649 / 0.0671 / 0.1047 |
| yor | 0.1478 ± 0.0056 | 0.0938 ± 0.0010 | 0.1429 / 0.1539 / 0.1465 |
| wol | 0.1238 ± 0.0057 | 0.0852 ± 0.0029 | 0.1274 / 0.1269 / 0.1173 |
| fon | 0.3050 ± 0.0034 | 0.330 ± 0.0041 | 0.3051 / 0.3016 / 0.3084 |
| bbj | 0.4221 ± 0.0521 | 0.389 ± 0.0033 | 0.3621 / 0.4487 / 0.4556 |

- **Table 3:** fill the BiLSTM-CRF column for all five languages with mean ± std; the `wol`,
  `fon`, `bbj` dashes go.
- **§5.2 "nearly ties" paragraph (lines ~409-415):** no longer holds as written. Over three seeds
  `ibo` is 0.079 ± 0.022 against 0.060 ± 0.002; the single seed-42 value (0.0649) was the best of
  three. The sentence "Because the baseline is a single run, we cannot say..." is now answered.
- **New finding for §5.2:** on Fon the BiLSTM-CRF beats ByT5 on every seed (0.302-0.308 against
  0.326-0.334). The "purpose-built beats zero-shot LLM" framing is unaffected, but any wording
  implying ByT5 beats the simple baseline everywhere must change.
- **Seed sensitivity:** `ibo` and `bbj` vary across seeds in DER only; CER spread is ≤0.0012 for
  every language (`aggregated.<lang>.cer.std`). `bbj` seed 42 (0.362) beat ByT5 while the mean
  does not, so single-seed reporting would have flipped the `bbj` comparison.
- **Line 356:** check that the BiLSTM-CRF skeleton violation rates (`yor` 0.0026, `wol` 0.018,
  identical across seeds) still match the claim "identical ... for the BiLSTM-CRF baseline".
- **Figure 4 spec:** BiLSTM-CRF now has all five languages with error bars; data source becomes
  `results/bilstm_crf_baseline_3seed.json`.
- **§7 line ~662:** the matched-seed BiLSTM-CRF run is no longer future work; remove it from the
  list of experiments that "would also tighten" claims.
- **§9.4 compute and Appendix A:** the runs recorded 14.1 CPU-hours, but wall-clock time varied
  with laptop load (identical `ibo` runs took 33-104 min, `wol` 18-60 min). **Decision for the
  user:** report the total as recorded with that caveat, or report CPU time only as a range.

### NFD hypothesis for Table 4 (#17)

Source: `results/reproduce_ayoola_yad_nfd.json`.

- **§5.3 lines ~462-468:** the test has now been run, and it rules the NFD explanation out. CER
  is 0.111 under NFC and 0.096 under NFD, against the published 0.3485 (NFD moves it further
  away, -72.5% against -68.1%). WER (0.200) and DER (0.142) are unchanged by the form. The CER gap
  remains unexplained; replace "the most likely cause ... single most useful follow-up" with the
  result.
- The rerun reproduced `results/reproduce_ayoola_yad.json` exactly (all ten differences 0.0), in
  141 min on the laptop CPU (`elapsed_minutes` is in the rerun's own output in
  `C:\Users\ic\afrinorm_local_runs\yad\`, not in the repo). Add to §9.4.
- **Unchecked lead, not for the paper yet:** scoring the undiacritized input with no restoration
  gives CER ≈ 0.345 under this harness, close to the published 0.3485. Check Ayoola & Olukanmi's
  methods section before saying anything about it.

## 2. Reference fixes from the 2026-10-15 audit (APPLIED 2026-10-19, checked against Crossref; Malema pages and the Aremu/Anuoluwapo name order still open)

- Ayoola & Olukanmi 2026: first author is **Joshua I. Ayoola** (bib says Gbolahan). Also: it is an
  evaluation of existing models, not a new system (already reworded in Section 2).
- Reasat et al. 2023: published at LREC-COLING 2024, pp. 17019-17030, DOI 10.63317/37suky3sqer9;
  first author **Md. Nazmuddoha Ansary**, Reasat third of 9. Cite as Ansary et al. (2024).
- Siminyu et al. 2023: co-author is **Kọ́lá Túbọ̀sún** (bib renders Túbòsún, Kọlá). Check the
  Aremu/Anuoluwapo surname order against the byline. Record adds Patterns 4(8), 100820.
- Stankevičius et al. 2022: published in Applied Sciences 12(5), 2636, DOI 10.3390/app12052636,
  with 5 authors (add Kapočiūtė-Dzikienė, Briedienė, Krilavičius).
- Adelani et al. 2022: published at NAACL 2022, pp. 3053-3070, DOI 10.18653/v1/2022.naacl-main.223.
- DOIs and full author lists for the remaining older entries (the audit lists them). Malema et al.
  2022: byline (Consensus lists Motlhanka first), journal details and pages unconfirmed.
- Section 6 says Cohen & Pinter's framework is intended as a pre-registered prediction; their
  abstract does not say this.

## 3. Content gaps found, not yet drafted

- Section 5.2: discuss the live LLM-versus-specialist debate (Toyin et al. 2026 found LLMs ahead;
  Ayoola and Olukanmi 2026 found the fine-tuned model ahead). The claim that Yorùbá is "by far the
  best-represented of the five in web-scale pretraining data" has no source.
- Section 3: optionally cite the ÌròyìnSpeech text corpus (Túbọ̀sún et al., arXiv 2610.05366),
  which reports mixed composed/decomposed Unicode in more than 60% of Yorùbá lines.
- Appendix C: decide whether to state that the zero-shot LLM predictions were not retained.
- Review question 3: how the abstract describes code availability while the repo is private.
- Front matter: authors, acknowledgements, funding, competing interests, author contributions;
  ethics determination (Section 9.3).

## 4. Sections that the planned runs will change

| Run (issue) | Paper sections to update |
|---|---|
| NFD rescoring (#17) | §5.3 calibration paragraph, Table 4 |
| BiLSTM-CRF seeds (#18), other languages (#15) | Table 3, §5.2 near-tie paragraph, Figure 4 |
| Ewe 5-epoch CER run (#19) | §5.4 Ewe paragraph, §7 "left as future work" sentence |
| Error analysis (#20) | new §5.5 |
| Skeleton projection on/off (#21) | Appendix D or new appendix, §4.2/§4.3 |
| Seeds 45 and 46 (#23) | Table 2, Appendix B, §5.1 (see 1a), §6 correlations and p-values, Figure 3 |
| Few-shot LLM (#24) | Table 3, §5.2 |
| Joint multilingual model (#25) | new results subsection, §7 |
| Any new GPU run | §9.4 compute footprint, Appendix A |
