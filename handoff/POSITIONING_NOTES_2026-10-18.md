# Positioning notes for the paper (2026-10-18)

Notes from a conversation on where the field's debate is and how to angle the paper. Nothing
here has been applied to `PAPER_DRAFT.md`. **Start here on 2026-10-19.**

Source: live searches with the FastTrack literature connector (`map_topic_debate`,
`run_duplication_test`, `search_papers`, `get_journal_profile`) on 2026-10-18. Every paper
below is a lead from its abstract or record. Open and read it before citing it or making any
claim about what it found.

## The results these notes rest on

- **Five seeds** (`results/train_5seed.json`): every seed ranks the languages the same way,
  ibo < wol < yor < fon < bbj.
- **Joint model** (`results/extra_runs_summary.json`): lower DER than the separate models in 14
  of 15 language-seed pairs (mean -5.1%). The exact p is 0.0001 over the pairs, but 0.25 with
  the seed as the unit (n=3).
- **ByT5-base on yor:** DER 0.0890 ± 0.0008 against 0.0946 ± 0.0014 for ByT5-small.
- **Zero-shot Llama 3.3 70B:** loses to fine-tuned ByT5 on all five languages
  (`results/zeroshot_llm/`).
- **Error analysis** (`results/error_analysis.json`): in bbj and fon, errors fall mostly on
  words with several spellings, and the model falls back on the majority spelling. The marks it
  gets wrong are tone marks.
- **Evaluation artifacts:** U+00A0 no-break spaces in AfriADR's bbj references inflate CER
  (`results/projection_on_off.json`). DER has no single agreed definition (Section 5.3).

## Where the debate is

### 1. The live argument: do LLMs beat small specialist models?

Papers from 2025-2026 disagree:

| Paper | Finding (from the abstract) | Cited in the draft? |
|---|---|---|
| [Toyin, Magdy & Aldarmaki 2026, "Are LLMs Good Text Diacritizers? An Arabic and Yoruba Case Study"](https://doi.org/10.63317/5cm5exvnmd9r) (LREC 2026) | Many off-the-shelf LLMs beat specialised diacritization models. Smaller models hallucinate. A little fine-tuning helps for Yorùbá. | Yes |
| [Ayoola & Olukanmi 2026](https://doi.org/10.3390/app16126195) (Applied Sciences) | The specialised mT5 model slightly beats GPT-5.2 and Gemini 3.1 Pro on Yorùbá. | Yes |
| [Gali & Muhammad 2026, "Yo-ByT5"](https://doi.org/10.48550/arxiv.2610.01634) (arXiv, October 2026) | ByT5-small matches the strongest existing Yorùbá model with half the parameters. Calls for a larger benchmark. | Yes |
| [Coto-Solano et al. 2025](https://openalex.org/W7117174449) (arXiv; Bribri and Cook Islands Māori) | Fine-tuned byte-level models perform best. Zero-shot performs poorly. Reliable performance needs about 10,000 words. | Yes, but as 2026; the arXiv record is 2025. Check the year in the reference audit. |
| [AfroBench, Ojo et al. 2025](https://doi.org/10.18653/v1/2025.findings-acl.976) (Findings of ACL) | LLMs still lag on African languages across many tasks. | Yes |

**Where the paper fits:** a small fine-tuned byte-level model beats a 70B LLM on all five
languages, over five seeds, under one shared protocol. That is broader and more controlled
evidence than any single-language study above.

### 2. The quieter thread: disagreement may come from how things are measured

- [Ojo 2026, "Evaluation Mirage"](https://doi.org/10.82308/56062) (McGill thesis): evaluation
  design shapes the story of progress, and averages hide fragility. **Not cited yet.** The draft
  cites only Ojo et al.'s AfroBench (2025).
- [Gorman & Pinter 2025, "Don't Touch My Diacritics"](https://doi.org/10.18653/v1/2025.naacl-short.25)
  (NAACL 2025, short paper): on how NLP pipelines handle diacritics. **Not cited yet.** Read it
  for the normalisation and artifact angle (the no-break-space finding, the NFD check of §5.3).

### 3. Why some languages are harder

- [Cohen & Pinter 2026](https://doi.org/10.63317/4kjv4dd3gzev) (CAWL @ LREC 2026): corpus-level
  diacritic-complexity metrics predict restoration accuracy across 15 languages. Cited in §6.
- The error analysis adds a mechanism: tone ambiguity, and a fall-back on the majority spelling.

## Caution to check first tomorrow

[Chen, Adebara & Abdul-Mageed 2024, "Interplay of Machine Translation, Diacritics, and
Diacritization"](https://doi.org/10.48550/arxiv.2404.05943) (arXiv). It covers 55 languages,
36 of them African, trains diacritization models (with and without MT multitask), and proposes
diacritic-complexity metrics that correlate with performance.

The draft cites it only for the translation side. It is the closest existing work to two of our
claims, the joint model and the complexity analysis. Read its method before calling the joint
model new or "first":
- Did it train one model across languages?
- On which data?
- With what evaluation?

**Checked 2026-10-19** (arXiv 2404.05943, Sections 3-4.5):
- **Separate models per language.** "For every pair of train size and language pair … we build
  four types of models." Transformer from scratch (Fairseq), character level after NFKD
  decomposition, on the parallel Bible corpus (36 African languages, up to about 5k examples
  each). There is no single model across languages, so **the joint model does not overlap**.
  Angle B stands, worded as "to our knowledge".
- **They propose complexity metrics** (DCR, DWR, DBR, DWSR, AED, WAED) that "show high
  correlation with model performance" across their languages. That is prior work for §6, and §6
  must cite it alongside Cohen & Pinter (2026). The draft cites Chen et al. only for MT.
- Their diacritization metrics are DER and WER (Abandah et al., 2015).

## Three angles (to decide on 2026-10-19)

| Angle | One-line story | Strength | Risk |
|---|---|---|---|
| A. The careful referee | A small specialist model, tested properly across five languages, clearly beats a large LLM. | Enters this year's live debate with the broadest controlled evidence. | Others are publishing on the same question. |
| B. One model for many languages | One small model serves all five languages as well as or better than five separate ones. | New and practical: one system to maintain, and it extends to new languages. 14 of 15 pairs. | Chen et al. (2024) may already cover part of it. The gains are modest except for wol. |
| C. Why the hard languages are hard | What actually goes wrong, and why measurements disagree. | Explains the debate instead of only joining it. Ties §5.3, §6 and #20 together. | A weaker headline on its own. |

Working suggestion, not decided: layer them. A is the frame, B the main new result, C the
explanation. This is linked to the open decision of whether the joint model is a supporting
result or the headline system (HANDOFF entry 41).

## Decision (2026-10-19): option D, "a working system"

D is the toolkit plus the released joint model as the product, with angles A and C as the
evidence. Checked against the FastTrack tools:
- **Original gap statement.** D is the gap validated earlier ("added through configuration
  alone … one shared evaluation protocol"), plus a released multi-language model.
- **Duplication test.** No near-duplicate. The closest are:
  - [Náplava et al. 2018](https://doi.org/10.63317/4nbymfmstb9a): an open tool for European
    languages. Cited.
  - [Orife 2018](https://doi.org/10.21437/interspeech.2018-42): released Yorùbá models. Cited.
  - [Janssen 2026, UDMorph and flexiPipe](https://doi.org/10.18653/v1/2026.africanlp-main.13):
    a usable pipeline for 33 African languages that stresses Unicode normalisation. **Not cited
    yet; add it.**
- **Debate.** D still answers the LLM-versus-specialist thread and the evaluation thread, as
  evidence.
- **Citation traction.** In this niche, papers that release something usable keep being cited:
  - Náplava 2018: 25 citations.
  - Orife 2018: 21.
  - Nekoto et al. 2020 (participatory MT): 190.

  Method-only diacritization papers often have 5-17. A 2026 Tibetan NLP survey names low
  release rates (29%) as a gap.
- **Risk.** Strict reviewers may read a system paper as engineering. The paper keeps the full
  evidence. A JOSS companion paper stays an option for later.

## Venues

The shortlist in `handoff/PAPER_REVISION_PLAN.md` (issue #27) still fits:

| Venue | Notes (OpenAlex, 2026-10-18) |
|---|---|
| Language Resources and Evaluation (Springer journal) | Linked to LREC, where Toyin et al. and Cohen & Pinter appeared. Suits angles A and C. (The profile lookup returned the LREC conference record: h-index 130.) |
| ACM TALLIP | Low-resource focus. h-index 43, two-year mean citedness 3.4. Earlier diacritization papers are there. |
| Natural Language Processing Journal (Elsevier) | Open access, APC about USD 1,740, h-index 28, two-year mean citedness 10.6. Jimoh et al. (2025) is there. |
| Computer Speech & Language | On the shortlist; not profiled today. |

Check Web of Science indexation at mjl.clarivate.com; no open tool reports it.

## Plan for 2026-10-19

1. Read Chen et al. (2024) closely. This settles how boldly angle B can be stated.
2. Read Gorman & Pinter (2025).
3. Decide the angle (A, B, C or a mix) and whether the joint model is the headline.
4. Decide the target venue.
5. Only then draft paper edits, with the paper-writing-coach and FastTrack standard, for the
   user to review.
