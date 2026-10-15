# Pending paper edits (parked 2026-10-15)

The user paused work on `PAPER_DRAFT.md` on 2026-10-15 until the remaining experiments have run
(see `handoff/RUN_PLAN.md`). Results may change what the paper says, so nothing below has been
applied. Resume from here once the runs are in.

## 1. Drafted and approved in principle, not applied

### 1a. Section 5.1: replace the seed-variance half of the paragraph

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

## 2. Reference fixes from the 2026-10-15 audit (not applied)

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
