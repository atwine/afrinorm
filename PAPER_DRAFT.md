# AfriNorm — paper draft

**Title:** AfriNorm: An Open, Extensible System for Diacritic Restoration in African Languages

## Authors and Affiliations

[PLACEHOLDER — affiliations and corresponding author to confirm]

Mugume Twinamatsiko Atwine$^{1}$, Muwonge Lawrence$^{1}$, Kintu Timothy$^{1}$, Khalifan Muwonge$^{1}$, Ronald Galiwango$^{1}$, Grace Kebirungi$^{1}$, Daudi Jjingo$^{1}$

$^{1}$ Affiliation One, City, Country
$^{2}$ Affiliation Two, City, Country

Corresponding author: name@example.com

## Keywords

diacritic restoration, African languages, low-resource NLP, byte-level models, ByT5, multilingual
models, evaluation protocol, error analysis, AfriADR

## Abstract

Many African languages mark tone and vowel quality with diacritics, so words with different meanings
can share one undiacritized spelling. Much digital text in these languages omits the marks, leaving
the ambiguity to readers and to language technologies. Neural diacritic restoration for African
languages has been developed one language at a time, and published systems are scored on different
test sets and metric definitions. What is missing is a reusable implementation to which a language
can be added without new code, evaluated under one protocol. We present AfriNorm, an open system
that fine-tunes the byte-level model ByT5-small to restore diacritics. A language is added through a
configuration file and a data loader. We evaluated AfriNorm on the five AfriADR languages with five
seeds and nine metrics, against two baselines. Across them, the diacritic error rate ranged from
0.0602 for Igbo to 0.387 for Ghomálá', and all five seeds ranked the languages identically. A single
joint model lowered the error rate for every language, by 5.1% on average, at no extra training
cost. A zero-shot 70B large language model performed worse on all five languages. In Fon and
Ghomálá', most errors fell on words whose tone marks vary across the training data. Ewe was added
without code changes (error rate 0.645 over three seeds), but the Bambara and Twi source text
carried too few diacritics to evaluate. All inputs had their diacritics removed automatically, and
naturally written text was not evaluated. The code and trained models will be released.

---

## 1. Introduction

Many African languages are written with diacritics, such as tone marks, underdots and accents,
that carry meaning. In Yorùbá, "Sugbon sibesibe, Mama o gbagbo" and its diacritized form,
"Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́", are different sentences to a reader and to a model (example from
Ojo et al., 2025). A keyboard without Yorùbá support produces only the first. In Hausa, removing diacritics increases
the number of homographs (Abubakar et al., 2024). The marks are nonetheless often absent: input
methods for them are hard to reach or cumbersome, and most electronic text in many African
languages is written in plain ASCII (Scannell, 2011). For Yorùbá, diacritics are omitted from
almost all electronic text, although they are vital for speech and language processing (Orife,
2018). A systematic review of Yorùbá NLP names diacritic dependency as a significant obstacle
(Jimoh et al., 2025). The cost for downstream tasks is less settled. In a controlled study on
Bible text, translation into English from 36 African languages was largely unaffected when source
diacritics were removed (Chen et al., 2024).

Diacritic restoration is a well-studied task, and several of its components already work. Before
neural methods, De Pauw et al. (2007) applied one machine-learning method to seven African
languages. Scannell (2011) built an open-source package on that approach and trained models for
more than 100 languages. Neural methods followed. Byte-level sequence-to-sequence models, which
need no language-specific vocabulary, have since performed well across unrelated languages and
small corpora (Stankevičius et al., 2022; Coto-Solano et al., 2026). A shared test set also
exists: the AfriADR benchmark covers five African languages (Ojo et al., 2025).

Neural restoration for African languages has nevertheless been rebuilt one language at a time.
For Yorùbá alone, a sequence-to-sequence model (Orife, 2018), a syllable-based LSTM (Ogheneruemu
et al., 2023), a T5 model (Olawole et al., 2024) and a ByT5 model (Gali and Muhammad, 2026) were
each reported as a separate system. The most recent of these was compared against five publicly
released Yorùbá models. The same byte-level recipe was also reapplied to Kashmiri (Malik et al.,
2026). The one multilingual neural study of African languages that we found examined restoration
alongside translation (Chen et al., 2024), and we found no released implementation of it. Evaluation is
fragmented in the same way. Published systems are scored on different test sets and with
different metric definitions, so their numbers are not directly comparable (Section 5.4). What is
missing for African languages is a reusable neural implementation to which a language can be
added without new code, together with one evaluation protocol applied to every language.

This paper presents AfriNorm, an open system that fine-tunes ByT5-small for diacritic
restoration from a configuration file and a data loader. The system contribution is AfriNorm
itself. Its training and evaluation code stayed unchanged when a second corpus, MAFAND-MT, was
added for three further languages, and one joint model serves all five AfriADR languages with a
lower error rate than five separate models. The code and trained models are to be released
(Section 9.1). The evaluation contribution is one protocol applied to all five AfriADR languages.
It uses five seeds and nine metrics, reports a skeleton violation rate with every score, compares
a BiLSTM-CRF tagger and a zero-shot 70B language model under the same harness, and calibrates
the harness against a published evaluation. The analysis contribution explains where the
remaining errors fall, through an error analysis and the diacritic complexity measures of Cohen
and Pinter (2026). Sections 3 to 6 present these in turn, and Section 7 discusses what the
results do and do not establish.

---

## 2. Related Work

A benchmark for this task already exists. AfriADR, part of Masakhane's AfroBench evaluation
suite, covers five languages and was built by stripping diacritics from the MAFAND-MT
news-translation corpus (Adelani et al., 2022; Ojo et al., 2025). AfroBench was designed to
measure how large language models perform on African languages, not to provide a restoration
tool. All five-language results in this paper are reported on AfriADR, and Section 5.5 extends
past it. Masakhane frames its work as participatory research (Nekoto et al., 2020). A stakeholder
study of African language technology calls for shared goals across organisations, given existing
power asymmetries (Siminyu et al., 2023). This paper therefore builds on AfriADR and MAFAND-MT
instead of proposing a competing benchmark.

Restoration for African languages began with methods that covered many languages at once. De Pauw
et al. (2007) restored diacritics from local graphemic context and applied the same method to
Ciluba, Gikuyu, Kikamba, Maa, Sesotho sa Leboa, Tshivenda and Yorùbá. Scannell (2011) implemented
a variant of that algorithm as an open-source package and trained models for more than 100
languages from web data. Scannell's task is wider than the one studied here. It also restores
modified letters such as ɛ and ɔ, which AfriNorm treats as base letters (Section 5.5). Rule-based
systems have also been built for single languages, such as Northern Sotho (Malema et al., 2022).

Neural restoration for African languages has instead advanced one language at a time. Yorùbá
alone has a sequence-to-sequence model (Orife, 2018), a syllable-based LSTM (Ogheneruemu et al.,
2023), the YAD benchmark with a Yorùbá T5 model (Olawole et al., 2024) and a ByT5 model (Gali and
Muhammad, 2026). Gali and Muhammad compared their model with five publicly released Yorùbá models
on the YAD benchmark. Ayoola and Olukanmi (2026) compared two Yorùbá-specific models with GPT-5.2
and Gemini 3.1 Pro on the same test set, and the fine-tuned mT5 model scored slightly ahead.
Toyin et al. (2026), by contrast, found that many off-the-shelf language models outperformed
specialised diacritization models for Arabic and Yorùbá. For Hausa, diacritics have been
addressed inside speech recognition instead (Abubakar et al., 2024). The one multilingual neural
study that we found covers 36 African and 19 European languages (Chen et al., 2024). It examines
how restoration and translation affect each other, and we found no released implementation.

The architecture adopted here has prior evidence beyond African languages. Stankevičius et al.
(2022) fine-tuned ByT5, which needs no language-specific model structures, on benchmark data for
12 languages plus Lithuanian. Their models restored diacritics in words unseen during training
with over 76% accuracy. Language-independent neural tools with released code also exist for other
languages. Náplava et al. (2018) combined a character-level recurrent network with a language
model and built restoration datasets for twelve languages, none of them African. Náplava et al.
(2021) evaluated a BERT-based model on twelve languages. Coto-Solano et al. (2026) found
fine-tuned character-level models best for Bribri and Cook Islands Māori, with reliable
performance from about 10,000 words of data. Massively multilingual models performed worse under
the same data constraints. Malik et al. (2026) applied ByT5-small with skeleton-preserving
inference to Kashmiri and released the model, data and code.

How text is handled before any model is trained also affects diacritics. Gorman and Pinter
(2025) argued that common preprocessing steps, including inconsistent encoding of accented
characters and the stripping of diacritics, degrade NLP systems across languages and scripts.
Janssen (2026) released flexiPipe, a uniform front-end for NLP pipelines in 33 African languages
built on Universal Dependencies-compatible training data. It includes Unicode normalisation,
which it identifies as an often overlooked step with a significant effect on African NLP. AfriNorm normalises
all text before training (Section 3), and Section 5.1 reports an encoding artifact in the
AfriADR references that affects one metric.

Which languages are hardest to restore has also been studied. Cohen and Pinter (2026) proposed
corpus-level, information-theoretic measures of how strongly a writing system relies on
diacritics. Across 15 languages, higher values were associated with lower restoration accuracy,
and structural measures were strongest for scripts that combine several marks. Chen et al. (2024)
proposed six language-agnostic complexity metrics and found them correlated with restoration
error across their 36 African and 19 European languages. Section 6 applies the measures of Cohen
and Pinter to the five AfriADR languages.

These strands leave one combination unaddressed. Statistical packages covered many African
languages but predate neural models. Neural systems for African languages each target a single
language. Language-independent neural tools exist, but the twelve-language dataset built for them
includes no African language. We found no released implementation of the multilingual neural study.
Usable NLP pipelines for many African languages exist, but none that we found restores
diacritics. To our knowledge, no
existing implementation lets a new African language be added to a byte-level restoration model
through configuration alone and scores every language under one protocol. AfriNorm
addresses that combination, although none of its individual components is new.

---

## 3. System Design

AfriNorm treats diacritic restoration as a byte-level sequence-to-sequence task and fine-tunes
ByT5-small (300M parameters). It trains either one model per language or one joint model for
several languages at once (Section 4.5), and it can swap in the larger ByT5-base (Section 5.2).
Byte-level input and output, rather than a subword
vocabulary, is the single architectural choice that makes the rest of this section possible.
It requires no language-specific vocabulary or tokenizer: every script this benchmark covers,
including combining diacritic marks, is representable as UTF-8 bytes with no out-of-vocabulary
risk, so adding a language never requires extending or retraining a tokenizer. It performs well
under exactly the data conditions this benchmark presents — a few thousand sentence pairs per
language rather than billions of tokens — where massively multilingual models performed less
well in a comparable low-resource study (Coto-Solano et al., 2026). It is also the architecture the most recent
single-language systems in this space have converged on independently (Section 2), evidence
that this is not an idiosyncratic choice for this benchmark alone.

A language is added to AfriNorm through a small declarative configuration rather than new code.
Figure 1 shows the configuration for Ghomálá' (`bbj`), one of the five AfriADR languages this
paper reports on.

```yaml
language: ghomala
iso_code: bbj
script: latin_extended
diacritic_inventory: ["̀", "́", "̂", "̈", "̌", "̣", "̧", "̩", "᷅", "᷆"]
source_corpus: afriadr
skeleton_preserving: true
eval_metrics: [cer, wer, der, wder, bleu, chrf]
```

**Figure 1: A real, active language configuration (`configs/languages/bbj.yaml`).**

The configuration declares a language's diacritic inventory, script, and which metrics apply;
it does not implement anything. The corresponding data loader is the only place language- or
corpus-specific code exists, and every loader exposes the identical two-argument interface,
`load_split(language, split)`, returning aligned undiacritized-input and diacritized-target
pairs. This interface is what lets the training and evaluation pipeline stay entirely
language-agnostic: the same code trains and scores any language whose loader implements it,
regardless of what corpus that loader draws from.

We treat this claim as something to demonstrate, not assert. AfriADR's five languages come
already paired by construction, since the benchmark itself is built by stripping diacritics
from clean text. The three language-extension results in Section 5.5, by contrast, are sourced
from MAFAND-MT, a translation corpus never designed for this task, and required a second loader
that first strips diacritics from real text using the same base-letter/combining-mark
decomposition the evaluation harness itself uses, then exposes the same `load_split` interface.
Training and evaluation code required no changes to accommodate this second, structurally
different data source — the only new code was the loader and the per-language configurations.
We take this as direct empirical evidence for the paper's system contribution: a language is
added by supplying a config and a corpus, not by writing a new training pipeline.

Two further constraints are enforced in code rather than left as hoped-for model behavior. At inference, output is
constrained to a skeleton-preserving projection: the model's output is aligned to the input on
base letters, and a diacritic mark is kept only where that alignment holds, so the model may add,
remove, or change a diacritic mark but can never alter a base letter that was already correct.
Malik et al. (2026) use the same constraint, under the same name, in their Kashmiri system to
keep the original base-letter sequence intact. Before training, all text is normalized to Unicode's
composed form (NFC): without this step, a visually identical character can be represented by two
different byte sequences depending on whether it arrives precomposed or as a base letter plus a
combining mark, silently splitting one character into two distinct training targets. Ansary et
al. (2024) report that inconsistent Unicode encoding produces malformed words in Indic scripts
and propose a normaliser for it.
We confirmed that the composed-versus-decomposed split was directly relevant here, finding that one of the
five AfriADR languages had the majority of its rows stored in decomposed form before this
normalization was applied. An isolated ablation on that language (`bbj`), holding an unrelated
decoding fix from the same development phase constant, measures the effect directly rather than
assuming it: DER moved from 0.391 without NFC normalization to 0.386 with it (Appendix D). The
effect is real but small — normalization is not the primary reason `bbj` remains the hardest
language in Table 2, which Section 6 addresses instead — and we keep the fix on correctness
grounds regardless of its measured size.

The evaluation harness is shipped as a standalone, importable module rather than embedded in
any one training script, so it can be reused independently of AfriNorm's own model. Section 4.3
details the metrics it computes, the motivation for reporting all of them together, and one
known limitation of its alignment step that every score it produces must be read alongside.
Figure 2 summarizes the full pipeline, separating the per-language configuration and loader from
the stages every language shares.

![Figure 2](paper_figures/figure2_workflow.png)
**Figure 2: How AfriNorm works. Adding a language touches only the first two stages, a configuration file and a data loader; every later stage is shared by all languages. Model weights are not yet public (Section 9.1). Generated by `scripts/make_paper_figures.py` (`paper_figures/figure2_workflow.pdf`).**

---

## 4. Experimental Setup

### 4.1 Benchmark

We evaluate on AfriADR (Masakhane/AfroBench), a diacritic-restoration benchmark covering five
languages — Ghomálá' (`bbj`), Fon (`fon`), Igbo (`ibo`), Wolof (`wol`), and Yorùbá (`yor`) —
built by stripping diacritics from the MAFAND-MT news-translation corpus. Table 1 gives the
real per-language split sizes.

**Table 1: AfriADR split sizes**

| Language | Train | Validation | Test |
|---|---:|---:|---:|
| Igbo (`ibo`) | 6,998 | 1,500 | 1,500 |
| Yorùbá (`yor`) | 6,644 | 1,544 | 1,558 |
| Wolof (`wol`) | 3,360 | 1,506 | 1,500 |
| Fon (`fon`) | 2,637 | 1,227 | 1,579 |
| Ghomálá' (`bbj`) | 2,232 | 1,133 | 1,430 |

Languages span roughly a 3x range in training-set size, from `bbj`'s 2,232 examples to `ibo`'s
6,998 — a realistic low-resource regime rather than a curated, size-matched benchmark.

### 4.2 Model and training

We fine-tune ByT5-small (300M parameters), a byte-level sequence-to-sequence model. The main
experiments train one model per language. Section 4.5 describes the joint model, and one
comparison uses ByT5-base (580M parameters) on Yorùbá with the same settings. Training runs for
5 epochs per seed (10 for Ewe, Section 5.5) with a batch size of 8, learning rate 5e-4, and mixed-precision training (`bf16`
where the GPU supports it, `fp16` otherwise). Inference uses greedy decoding with
`no_repeat_ngram_size=0` — an earlier default of 3 was found to forbid the correct output for
89-98% of real test references, since byte-level decoding legitimately repeats 3-byte
sequences constantly (a repeated accented vowel, a repeated short word); removing this
constraint improved DER by 55-82% relative across the languages it affected. Output is
constrained at inference to a skeleton-preserving projection: the model may only add, remove,
or change diacritic marks, never alter a base letter, aligning model output to input on base
letters and keeping the model's diacritics only where that alignment holds.

### 4.3 Evaluation metrics

We report nine metrics computed from one shared reference-hypothesis alignment pass: character
error rate (CER), word error rate (WER), diacritic error rate (DER), word-level diacritic error
rate (WDER), BLEU, ChrF, and diacritic precision/recall/F1. Eight of these are independent
quantities; diacritic recall is exactly $1 - \text{DER}$ by construction and is reported under
its own name only because this literature reports DER rather than recall. DER and WDER are
computed by decomposing text into base letters and their associated combining marks (Unicode
NFD) and scoring only the combining-mark positions, following the definition used elsewhere in
this literature — though we note in Section 5.4 that this definition is not universally
standardized across prior work, which motivates reporting the full metric set rather than DER
alone. Diacritic precision/F1 close a specific blind spot: DER alone cannot distinguish a model
that correctly restores diacritics from one that over-diacritizes everything, since both can
score a superficially low error rate on recall-oriented definitions.

The harness has one known limitation that every DER, WDER, and precision score it produces
should be read alongside. Reference and hypothesis are aligned on their base-letter sequences
before diacritic positions are compared. Where the hypothesis has inserted, deleted, or
substituted a base letter, the alignment has no clean way to separate a diacritic mistake from
a base-letter one, and every diacritic-bearing reference position in the misaligned span is
counted as an error — including positions the hypothesis may in fact have restored correctly. A
single misaligned base letter can therefore inflate DER for the rest of that span. Rather than
leave this invisible, the harness reports a *skeleton violation rate* — the fraction of sentence
pairs in which any base-letter misalignment occurred — alongside every score, so a reader can
judge how much of a given DER might be inflated by this effect. For a skeleton-preserving system
such as AfriNorm this rate is near zero and the effect is negligible (Table 2); for systems that
freely rewrite base letters, such as the zero-shot LLM in Section 5.3 and the external checkpoint
in Section 5.4, the rate is high and their DER should be read as an upper bound. A
character-level edit-distance alignment would remove this limitation and is future work.

### 4.4 Multi-seed protocol and checkpoint selection

A single training seed conflates genuine cross-language difficulty with random-initialization
noise. We trained each per-language model with five seeds (42 to 46) and report the mean and
sample standard deviation across seeds. The joint model, ByT5-base and the Ewe extension used
three seeds (42 to 44), and Section 5.2 compares the joint model with the per-language models at
those same seeds. Within each seed, we select the best checkpoint by evaluation-time CER rather than validation loss:
on an imbalanced byte-level vocabulary, where the large majority of bytes (base letters) are
almost always predicted correctly and only the diacritic marks are genuinely hard, loss and
diacritic-restoration quality can diverge, and a loss-selected checkpoint is not guaranteed to
be the one that best restores diacritics. One detail of this selection step is worth stating
for reproducibility: the CER used to rank checkpoints is computed on the decoder's raw
validation output, before the skeleton-preserving projection of Section 4.2 is applied, whereas
all test-set scores in Section 5 are computed after it. The two agree whenever the model already
preserves the skeleton, which the near-zero violation rates in Table 2 show is the norm here,
but they are not identical by construction.

### 4.5 Joint training

The joint model is one ByT5-small model trained on all five AfriADR languages at once. Each input
begins with a plain-text language tag, for example `<yor> `, and the targets are untagged, so the
model learns to drop the tag. The five training splits were pooled as they are, without up- or
down-sampling, and trained for 5 epochs. The joint model therefore saw the same examples, and
made about the same number of updates, as the five per-language models combined.

Checkpoint selection used validation CER computed for each language separately and averaged
with equal weight, so the larger languages do not choose the checkpoint for the smaller ones. At
test time, each language was scored separately: the tagged input was decoded, and the output was
projected onto the untagged input, exactly as for the per-language models. The 6-byte tag counts
toward the 512-byte input limit. It pushed four Fon sentences past that limit (one training, two
validation and one test sentence) that were not already over it. The full configuration is in
`scripts/train_joint_server.py`.

---

## 5. Results

### 5.1 Per-language benchmark

Table 2 reports diacritic restoration quality for the five AfriADR languages, as the mean and
sample standard deviation over five seeds (42 to 46). Appendix B reports the remaining metrics of
Section 4.3 in the same form.

**Table 2: Per-language ByT5-small, mean $\pm$ sample standard deviation over five seeds (42 to 46), best to worst DER. SVR = skeleton violation rate (Section 4.3), identical across seeds. Generated by `scripts/make_paper_tables.py` (`paper_tables/table2_main.md`).**

| Language | DER | CER | Diacritic F1 | SVR |
|---|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0602 $\pm$ 0.0030 | 0.0139 $\pm$ 0.0002 | 0.929 $\pm$ 0.001 | 0.000 |
| Wolof (`wol`) | 0.0866 $\pm$ 0.0029 | 0.0084 $\pm$ 0.0001 | 0.917 $\pm$ 0.001 | 0.018 |
| Yorùbá (`yor`) | 0.0946 $\pm$ 0.0014 | 0.0480 $\pm$ 0.0004 | 0.905 $\pm$ 0.001 | 0.003 |
| Fon (`fon`) | 0.330 $\pm$ 0.003 | 0.0845 $\pm$ 0.0006 | 0.684 $\pm$ 0.002 | 0.000 |
| Ghomálá' (`bbj`) | 0.387 $\pm$ 0.008 | 0.130 $\pm$ 0.005 | 0.604 $\pm$ 0.014 | 0.000 |

DER ranged from 0.060 for Igbo to 0.387 for Ghomálá'. Each of the five seeds, taken alone,
yielded the same ranking: Igbo, Wolof, Yorùbá, Fon and Ghomálá'. The largest standard deviation,
0.008 for Ghomálá', is about 40 times smaller than the 0.327 difference between Igbo and
Ghomálá'. Wolof and Yorùbá form the closest pair, and their seed ranges do not overlap. Wolof
scored between 0.082 and 0.090, and Yorùbá between 0.093 and 0.096.

Earlier single runs in this project placed Wolof and Yorùbá in the opposite order, with Wolof at
0.150 and Yorùbá at 0.096. Those runs differed from the final protocol in more than the seed.
Wolof was trained with a maximum sequence length of 256 instead of 512, and checkpoints were
selected by validation loss instead of CER. The change in Wolof, from 0.150 to at most 0.090,
lies far outside its spread across seeds. The reversal therefore reflects the protocol changes,
not seed variation.

Two data artifacts in AfriADR affect secondary columns of Table 2 but not DER. The non-zero
skeleton violation rates for Wolof and Yorùbá do not reflect model behaviour. In a fixed subset
of their test rows, the undiacritized input writes an ellipsis as three periods, while the
reference uses the single ellipsis character. Input and reference skeletons therefore differ
before any model is involved. The rates were identical across all five seeds and for the
BiLSTM-CRF baseline (Section 5.3), as expected of a data artifact.

The second artifact inflates CER for Ghomálá' and, slightly, for Wolof. In the Ghomálá' test
references, 3,999 spaces are no-break spaces (U+00A0), whereas the inputs use plain spaces.
Wolof has 233 such spaces and Fon 3. CER counts each one as an error for any output that keeps
the input's spacing, as skeleton projection does. With all whitespace collapsed to one plain
space, Ghomálá' CER fell from 0.128 to 0.087 and Wolof CER from 0.0084 to 0.0073 (seeds 45 and
46; Appendix E). DER, WDER and diacritic F1 skip whitespace and are unaffected.

Figure 3 plots the five seeds for each language.

![Figure 3](paper_figures/figure3_main_der.png)
**Figure 3: DER per language for ByT5-small over seeds 42 to 46. Each dot is one seed and the bar is the mean. The spread across seeds is small next to the gaps between languages, and every seed ranks the languages the same way. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure3_main_der.pdf`).**

### 5.2 One model for all five languages

We trained one ByT5-small model on all five languages at once (Section 4.5) and compared it with
the separate per-language models of Section 5.1. Both used the same training examples, five
epochs and the same seeds (42, 43 and 44). Table 3 and Figure 4 report the result.

**Table 3: One joint model against five separate models, ByT5-small, seeds 42 to 44. DER is the mean $\pm$ sample standard deviation over the three seeds; CER and F1 are means. Generated by `scripts/make_paper_tables.py` (`paper_tables/table_joint.md`).**

| Language | DER, separate (seeds 42-44) | DER, joint (seeds 42-44) | Change | CER separate / joint | F1 separate / joint |
|---|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0596 $\pm$ 0.0015 | 0.0572 $\pm$ 0.0019 | -4.1% | 0.0139 / 0.0138 | 0.929 / 0.930 |
| Wolof (`wol`) | 0.0852 $\pm$ 0.0029 | 0.0729 $\pm$ 0.0012 | -14.4% | 0.0084 / 0.0075 | 0.918 / 0.929 |
| Yorùbá (`yor`) | 0.0938 $\pm$ 0.0010 | 0.0926 $\pm$ 0.0013 | -1.3% | 0.0478 / 0.0468 | 0.906 / 0.908 |
| Fon (`fon`) | 0.330 $\pm$ 0.004 | 0.319 $\pm$ 0.002 | -3.4% | 0.0844 / 0.0829 | 0.684 / 0.693 |
| Ghomálá' (`bbj`) | 0.389 $\pm$ 0.003 | 0.379 $\pm$ 0.005 | -2.6% | 0.132 / 0.124 | 0.598 / 0.624 |

Joint DER lower in 14 of 15 language-seed pairs (mean relative change -5.1%). Exact sign-flip p over the pairs: 0.0001; with the seed as the unit (n=3): 0.25.

The joint model yielded a lower DER than the separate models for every language. The reduction
was largest for Wolof (14.4%) and smallest for Yorùbá (1.3%). The two smallest training sets,
Fon and Ghomálá', improved by 3.4% and 2.6%. Across the 15 pairs of language and seed, the joint
model was lower in 14, by 5.1% on average. The exception, Yorùbá with seed 42, differed by 0.1%.
CER and diacritic F1 moved in the same direction, with the largest F1 gain for Ghomálá' (0.598 to
0.624). The ranking of the five languages was unchanged in all three seeds.

![Figure 4](paper_figures/figure4_joint_vs_separate.png)
**Figure 4: Relative change in DER when one joint model replaces five separate models, per language and seed (seeds 42 to 44). Negative values favour the joint model; labels give the mean over seeds. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure4_joint_vs_separate.pdf`).**

The pairs are not independent, because within one seed all five languages share one joint
model. An exact sign-flip test over the 15 pairs yielded p = 0.0001, but it treats the pairs as
independent. With the seed as the unit, all three seeds favoured the joint model, by 5.5%, 5.7%
and 4.2%. Three seeds cannot reach conventional significance: the smallest attainable two-sided
p is 0.25. We therefore report the direction as consistent and the size as modest, with the
largest gain on Wolof.

The joint model also cost no more to train. One joint run took 168 to 172 minutes on one A100,
including scoring all five test sets. The five separate models took 175 minutes per seed in
total. One model serves all five languages, which is the configuration released with this
paper (Section 9.1). No raw output of the joint model repeated the language tag (0 of 22,701
test sentences).

A larger model is the other route to better scores. ByT5-base, trained for Yorùbá alone with
seeds 42 to 44, reduced DER from 0.0946 to 0.0890 (Table 4). Every ByT5-base seed scored below
every ByT5-small seed. On Yorùbá, the larger model therefore gained more than joint training
(0.0926). Each ByT5-base run took 77 minutes, against about 56 for ByT5-small. The larger model
did not change the ranking: Yorùbá with ByT5-base (0.0890) still trailed Wolof with ByT5-small
(0.0866).

**Table 4: ByT5-base against ByT5-small on Yorùbá, mean $\pm$ sample standard deviation over seeds. Generated by `scripts/make_paper_tables.py` (`paper_tables/table_byt5_base.md`).**

| Yorùbá (`yor`) | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| ByT5-small (5 seeds) | 0.0946 $\pm$ 0.0014 | 0.0480 $\pm$ 0.0004 | 0.905 $\pm$ 0.001 |
| ByT5-base (3 seeds) | 0.0890 $\pm$ 0.0008 | 0.0453 $\pm$ 0.0005 | 0.912 $\pm$ 0.001 |

### 5.3 Comparison to baselines

Table 5 and Figure 5 compare AfriNorm with two baselines scored by the same evaluation harness. The first is
a character-tagging BiLSTM-CRF, trained for 8 epochs on CPU with seeds 42 to 44 for all five
languages. The second is zero-shot prompting of Llama 3.3 70B Instruct in a 4-bit AWQ
quantization (`Meta-Llama-3.3-70B-Instruct-AWQ-INT4`). It was served locally through an
OpenAI-compatible endpoint with the server's default decoding parameters, one sentence per
request. A single fixed prompt (Appendix C) named the language and asked for the restored
sentence only, with no in-context examples.

**Table 5: DER by approach, mean $\pm$ sample standard deviation over seeds where a model was trained. SVR = skeleton violation rate (Section 4.3). Generated by `scripts/make_paper_tables.py` (`paper_tables/table3_baselines.md`).**

| Language | ByT5, per language (5 seeds) | ByT5, joint (3 seeds) | BiLSTM-CRF (3 seeds) | Zero-shot Llama 3.3 70B (4-bit) | LLM SVR | LLM diacritic precision |
|---|---:|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0602 $\pm$ 0.0030 | 0.0572 $\pm$ 0.0019 | 0.0789 $\pm$ 0.0224 | 0.543 | 0.61 | 0.14 |
| Wolof (`wol`) | 0.0866 $\pm$ 0.0029 | 0.0729 $\pm$ 0.0012 | 0.124 $\pm$ 0.006 | 0.843 | 0.57 | 0.18 |
| Yorùbá (`yor`) | 0.0946 $\pm$ 0.0014 | 0.0926 $\pm$ 0.0013 | 0.148 $\pm$ 0.006 | 0.389 | 0.83 | 0.61 |
| Fon (`fon`) | 0.330 $\pm$ 0.003 | 0.319 $\pm$ 0.002 | 0.305 $\pm$ 0.003 | 0.749 | 0.82 | 0.21 |
| Ghomálá' (`bbj`) | 0.387 $\pm$ 0.008 | 0.379 $\pm$ 0.005 | 0.422 $\pm$ 0.052 | 0.885 | 0.64 | 0.07 |

The zero-shot LLM lost to ByT5 on every language, by a wide margin: DER 0.389 to 0.885, against
0.057 to 0.387 for the two ByT5 systems. The LLM rewrote base letters in 57 to 83% of sentences, so under
the harness limitation of Section 4.3 its DER is an upper bound. Its diacritic precision,
however, does not depend on that limitation. On four of the five languages, most of the marks it
emitted were wrong (precision 0.07 to 0.21), so the gap there is not a scoring artifact. Yorùbá
was the exception, with precision 0.61 and the LLM's lowest DER.

These results bear on a current disagreement about LLMs for diacritization. Toyin et al. (2026)
found that many off-the-shelf LLMs outperformed specialised models on Arabic and Yorùbá. Ayoola
and Olukanmi (2026) found a specialised mT5 model slightly ahead of two commercial LLMs on
Yorùbá. Gali and Muhammad (2026) found that ByT5-small matched the strongest existing Yorùbá
model, and Coto-Solano et al. (2026) found fine-tuned byte-level models ahead of zero-shot
prompting for two Indigenous languages. Our comparison covers five African languages under one
protocol, and the fine-tuned model was ahead on all five. It tested one quantized model with one
zero-shot prompt. A few-shot prompt or an unquantized model could narrow the gap, and we did not
test either (Section 7).

The BiLSTM-CRF baseline was weaker than ByT5 on four languages and stronger on Fon. On Fon, it
scored 0.305 against 0.330 for the separate ByT5 models and 0.319 for the joint model. It was
ahead in every seed: its worst seed (0.308) scored below the joint model's best (0.317). On Igbo,
an earlier single run had suggested a near tie (0.065 against 0.060). Over three seeds the
BiLSTM-CRF scored 0.079 with a standard deviation of 0.022, because one seed reached 0.105. On
Ghomálá', its seeds ranged from 0.362 to 0.456. The best of them scored below every ByT5 seed,
but the mean (0.422) did not. A single seed would therefore have reversed the comparison on
Ghomálá'. We did not establish why the tagger does better on Fon.

![Figure 5](paper_figures/figure5_baselines.png)
**Figure 5: DER by approach on a log scale. Points are means over the seeds where a model was trained. The zero-shot LLM values are upper bounds under the harness limitation of Section 4.3. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure5_baselines.pdf`).**

### 5.4 Partial calibration check

To test whether the evaluation harness agrees with numbers published elsewhere, we scored a
pre-existing public checkpoint with no training involved. The checkpoint,
`Davlan/mT5_base_yoruba_adr`, is one of the four models evaluated by Ayoola and Olukanmi (2026).
We scored it on the same YAD test file that paper reports on (3,330 sentences, complete
diacritic removal). Table 6 compares the result with the published row.

**Table 6: Calibration against Ayoola & Olukanmi (2026), Table 4 (`mT5_base_yoruba_adr` row), scored under composed (NFC) and decomposed (NFD) Unicode. Generated by `scripts/make_paper_tables.py` (`paper_tables/table4_calibration.md`).**

| Metric | This harness (NFC) | This harness (NFD) | Published | Within 10%? |
|---|---:|---:|---:|---:|
| WER | 0.200 | 0.200 | 0.183 | Yes |
| WDER | 0.186 | — | 0.183 | Yes |
| BLEU | 66.5 | — | 68.7 | Yes |
| ChrF | 81.2 | — | 84.4 | Yes |
| CER | 0.111 | 0.096 | 0.349 | No |
| DER | 0.142 | 0.142 | 0.434 | No |

The result is a partial calibration, and we report it as one. The four word-level and
corpus-level metrics (WER, WDER, BLEU and ChrF) agreed with the published values within 10%.
This indicates that the harness reads the same test file, aligns the same words and scores them
as the original authors did. The two character-level metrics, CER and DER, disagreed by a factor
of about three, and in the same direction: ours were lower.

The two disagreements have different standings. For DER, a gap of this kind is expected. DER has
no single standardised formula in published work: the denominator, what counts as a diacritic
position and the handling of base-letter mismatches all vary. An internally consistent but
differently defined DER can therefore diverge substantially for the same model and test set.
CER, in contrast, has a standard definition (character edit distance over reference length), and
our implementation delegates to a widely used library.

We tested one explanation for the CER gap: a difference in what counts as a character. Our
harness compares text in composed Unicode form (NFC), where a base letter and its mark form one
character. A CER computed on decomposed text (NFD) counts each combining mark separately. We
rescored the same predictions under NFD (Table 6). CER fell from 0.111 to 0.096, moving further
from the published 0.349, while WER and DER did not change. The rescoring reproduced the earlier
NFC scores exactly. Normalisation form therefore does not explain the gap, and its cause remains
unidentified.

One further diagnostic matters for reading Table 6. The external checkpoint is not
skeleton-constrained: the harness reports a skeleton violation rate of 0.451, so the model
rewrote at least one base letter in 45% of test sentences. Under the harness limitation of
Section 4.3, that inflates our DER for this model. The direction of the disagreement (ours lower)
is therefore hard to attribute to alignment and more consistent with a difference in definition.
We take Table 6 as evidence that the harness is calibrated on the metrics with standard
definitions. Its character-level metrics are internally consistent but not shown to be
numerically comparable to this published source.

### 5.5 Language extension

Beyond the five AfriADR languages, we tested the configuration-driven extension path of
Section 3 on three further languages drawn from MAFAND-MT: Ewe, Bambara and Twi. Adding the new
data source required no change to the training or evaluation code. It needed only a new
per-language configuration and a data loader with the existing `load_split(lang, split)`
interface. This is the direct test of the system contribution.

**Ewe.** Over three seeds, AfriNorm reduced Ewe DER from 1.0 (the input left unchanged) to
0.645, with a standard deviation of 0.075 (Table 7). The seeds ranged from 0.576 to 0.724. This
spread is about ten times the largest standard deviation among the AfriADR languages (0.008 for
Ghomálá'), so a single Ewe run is a weak basis for comparison. CER changed little (0.0098),
because many Ewe sentences carry no mark at all (Table 8).

**Table 7: Ewe, ByT5-small, 10 epochs with CER-based checkpoint selection (top), and the ablation of the two changes from the first Ewe run at seed 42 (bottom). Generated by `scripts/make_paper_tables.py` (`paper_tables/table_ewe.md`).**

| Ewe, 10 epochs, CER selection | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| Seed 42 | 0.634 | 0.0097 | 0.454 |
| Seed 43 | 0.576 | 0.0094 | 0.499 |
| Seed 44 | 0.724 | 0.0103 | 0.372 |
| Mean $\pm$ std | 0.645 $\pm$ 0.075 | 0.0098 $\pm$ 0.0005 | 0.442 $\pm$ 0.064 |

| Ewe ablation (seed 42) | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| 5 epochs, selected by loss | 0.870 | 0.0109 | 0.209 |
| 5 epochs, selected by CER | 0.761 | 0.0101 | 0.342 |
| 10 epochs, selected by CER | 0.634 | 0.0097 | 0.454 |

Two changes separated the first Ewe run from the final configuration: the checkpoint-selection
metric and the epoch budget. The ablation in Table 7 isolates them at seed 42. Selecting the
checkpoint by CER instead of validation loss reduced DER from 0.870 to 0.761 at five epochs.
Training for ten epochs reduced it further, to 0.634. Each change therefore accounted for
roughly half of the total gain.

The ten-epoch budget was fixed before training, not tuned. Its aim was to give Ewe at least the
diacritic-bearing exposure of the smallest AfriADR language, `bbj`, whose text is fully
diacritized: $2{,}232 	imes 5 = 11{,}160$ example-epochs. The estimate took the share of
sentences carrying a mark from the Ewe test split (63%), which yielded
$11{,}160 / (2{,}026 	imes 0.63) pprox 8.7$ epochs, rounded up to 10. The training split
has a lower share (51%; Table 8), so ten epochs gave Ewe $1{,}035 	imes 10 = 10{,}350$
diacritic-bearing example-epochs, about 93% of the `bbj` figure.

**Bambara and Twi.** Neither language produced a usable DER, and an audit of the data explains
why (Table 8). The harness counts a diacritic only where a combining mark attaches to a base
letter. Letters such as ɛ, ɔ, ɲ and ŋ are base letters in their own right, so they are neither
stripped from the input nor scored. By this definition, the Bambara test split contains no
marked letters, and its training split contains five across 3,013 sentences. With no marked
positions to score, DER is undefined, and the harness reports it as 0.0 before and after
training. The stripped Bambara input still differs from the reference in 14% of test sentences,
but only because no-break spaces become plain spaces. Twi is nearly as sparse: its test split
contains one marked letter across 1,500 sentences, so its DER of 1.0 before and after training
records a single missed mark.

**Table 8: Diacritic coverage of the MAFAND-MT splits, counted with the same letter-unit decomposition that DER uses. Every AfriADR sentence carries a mark by construction. Generated by `scripts/make_paper_tables.py` (`paper_tables/table_coverage.md`, from `results/mafand_diacritic_coverage.json`).**

| Language (MAFAND-MT) | Train sentences | Train: share with a mark | Train: marked letters | Test sentences | Test: share with a mark |
|---|---:|---:|---:|---:|---:|
| Ewe (`ewe`) | 2,026 | 51.1% | 1,555 | 1,563 | 62.8% |
| Bambara (`bam`) | 3,013 | 0.2% | 5 | 1,500 | 0.0% |
| Twi (`twi`) | 3,337 | 3.1% | 118 | 1,500 | 0.1% |

Neither Bambara nor Twi therefore tests diacritic restoration on this corpus. A corpus that can
carry diacritics does not guarantee usable training signal. Auditing coverage before training is
a small, reusable step (`scripts/mafand_diacritic_coverage.py`; Section 7).

### 5.6 Where the errors fall

To locate the remaining errors, we grouped every test word by how its undiacritized form
appeared in the training split (seeds 45 and 46; `scripts/error_analysis.py`). A word was
unseen, seen with one spelling, or seen with several spellings that differ only in their
diacritics. Figure 6 and Appendix F report the result.

In Fon and Ghomálá', most words belong to the third group: 72% and 71% of test words had several
attested spellings in training. These words carried 75% and 67% of all word errors. In the other
three languages, this group was either smaller (16% of Wolof words) or easier: its error rate was
6.6% for Igbo and 11.0% for Yorùbá, against 32.6% for Fon and 35.1% for Ghomálá'.

The model restored such a word reliably when the correct spelling was also the most frequent one
in training: 88% to 99% of these words were correct across the five languages. It failed more
often when the sentence called for a less frequent spelling. Only 20.9% of these Fon words and
20.4% of these Ghomálá' words were restored correctly, against 54.2% for Yorùbá. Such cases were
also more common in the two hardest languages. They made up 36% of the Fon and 34% of the
Ghomálá' several-spelling words, against 8% for Igbo and Wolof and 19% for Yorùbá. When wrong,
the model chose the most frequent spelling in 63% to 84% of cases.

![Figure 6](paper_figures/figure6_error_analysis.png)
**Figure 6: Where word errors fall, means of seeds 45 and 46. Left: share of word errors by how the undiacritized form appeared in training. Right: share of several-spelling words restored correctly when the correct spelling is the most frequent one in training, and when it is a less frequent one. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure6_error_analysis.pdf`).**

The marks involved are tone marks. In Ghomálá' (seed 45), the most frequent substitutions
replaced a circumflex with an acute accent (1,417 letters) and a caron with an acute accent
(559). In Fon, grave and acute accents were exchanged in both directions (2,105 and 1,396
letters). The two hardest languages therefore fail on the same task: choosing between tone
marks that the training data attest for the same word. This mechanism is consistent with the
complexity analysis of Section 6, and Section 7 discusses what it implies for further data
collection.

---

## 6. Complexity Profiling

Section 5.1 established that restoration quality varies widely across languages, from a DER of
0.0602 for `ibo` to 0.387 for `bbj`. Chen et al. (2024) proposed corpus-level diacritic-complexity
metrics that correlate with model performance across 55 languages. Cohen & Pinter (2026)
proposed an information-theoretic framework that quantifies how strongly a writing system
depends on its diacritics, and found its metrics associated with restoration accuracy across
fifteen languages. We apply the second framework to the five AfriADR languages to test whether it
accounts for the difficulty gradient of Section 5.1.

Two caveats govern how this section should be read. A complexity metric is most informative
when computed before training, as a forecast of per-language difficulty. Here it was computed
after the final results were known, so what follows is a retrospective consistency check, not a
validated prediction. Second, the framework's published
description defines each metric per base character; the aggregation from per-character values to
one corpus-level number per language is our own information-theoretically motivated choice
(a frequency-weighted average for the two token-level metrics, a plain average over distinct
forms for the structural one), made without access to the original authors' reference
implementation. The numbers below are a good-faith implementation of the metrics as described,
not a certified reproduction of that paper's own pipeline, and are not directly comparable to
its published per-language values.

The framework yields four metrics per language, all computed over the correctly diacritized
side of the full AfriADR corpus (train, validation, and test combined, since these are
properties of the writing system rather than of any model): Rune Surprisal (RS), the conditional entropy of a letter's full diacritized form
given its base letter; Diacritic Token Surprisal (DTS), the same quantity scored per individual
mark rather than per whole form, so that stacked marks contribute separately; Diacritic
Structural Surprisal (DSS), a frequency-independent variant of DTS counting the number of
distinct diacritized forms a base letter can structurally take; and diacritic density, the
fraction of letters that carry a mark at all. Table 9 reports all four metrics alongside each
language's final DER from Section 5.1, and Figure 7 plots them against DER.

**Table 9: Complexity metrics against final DER (mean of five seeds), with the Spearman rank correlation and exact two-sided permutation p over the five languages. Generated by `scripts/make_paper_tables.py` (`paper_tables/table5_complexity.md`).**

| Language | DER (5 seeds) | RS | DTS | DSS | Density |
|---|---:|---:|---:|---:|---:|
| `ibo` | 0.0602 | 0.259 | 0.007 | 2.105 | 0.120 |
| `wol` | 0.0866 | 0.255 | 0.029 | 1.742 | 0.059 |
| `yor` | 0.0946 | 1.086 | 0.572 | 2.254 | 0.454 |
| `fon` | 0.330 | 0.772 | 0.326 | 2.506 | 0.265 |
| `bbj` | 0.387 | 0.743 | 0.334 | 2.340 | 0.229 |
| Spearman ρ vs DER |  | +0.5 | +0.7 | +0.8 | +0.5 |
| Exact p (two-sided) |  | 0.450 | 0.233 | 0.133 | 0.450 |

We computed the Spearman rank correlation between each metric and the five-seed DER of Table 2. DSS
correlates most strongly with DER ($\rho = 0.8$), followed by DTS ($\rho = 0.7$), with RS and
density tied at $\rho = 0.5$. With five languages, none of these reaches conventional
significance: the exact two-sided permutation $p$-values are 0.13 (DSS), 0.23 (DTS), and 0.45
(RS, density). The ordering of the four correlations nonetheless matches the finding of Cohen &
Pinter that, in scripts with several marks, structural complexity is most strongly associated
with restoration accuracy. With five languages, the correlations also depend heavily on single
values. Computed on the earlier single-run DERs of Section 5.1, in which Wolof and Yorùbá were in
the opposite order, they were 0.6 for DSS, 0.4 for DTS and 0.1 for RS and density.

Two languages illustrate a plausible mechanism behind this correlation. `bbj` has both the
highest DSS of the five languages and the smallest training set (Table 1), suggesting that its
weak result reflects a combination the framework predicts should be difficult: a large space of
structurally possible diacritic forms per base letter, paired with too little data to learn
which form applies where. `ibo`, at the opposite end, has by far the lowest DTS (0.007 bits,
near-deterministic given the base letter) alongside the largest training set, a combination
the framework predicts should be easy and that matches `ibo`'s status as the strongest-
performing language in Section 5.1. The error analysis of Section 5.6 supports the `bbj`
reading directly: most of its errors, and of Fon's, fall on words attested with several
spellings, where the model falls back on the most frequent one.

Given the two caveats that open this section and the $p$-values above, we treat the correlation
as a plausible mechanism consistent with the observed ranking, not as a validated predictor.
The direct test is a forecast for a language not yet trained: compute its profile first,
predict its DER band, then train. We leave that test to future work.

![Figure 7](paper_figures/figure7_complexity.png)
**Figure 7: Four complexity metrics against five-seed DER for the five AfriADR languages (n = 5), with Spearman ρ and the exact two-sided p. No line is fitted, because no correlation is significant. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure7_complexity.pdf`).**

---

## 7. Discussion

The results support the system claim of Section 3 in two ways. A second corpus and three further
languages were added without any change to the training or evaluation code (Section 5.5). One
joint model also matched or improved on five separate models for every AfriADR language, at no
extra training cost (Section 5.2), so a single model can serve the five languages. That joint
configuration is the one released with this paper (Section 9.1).

Producing these results at full scale also exposed defects that small-scale testing had not.
A checkpoint-selection step truncated outputs at a fixed length regardless of the target length.
A tokenizer performance defect appeared only on a full-size evaluation set. A padding value was
handled correctly for one array but not for a structurally identical second one. For a system
meant to be reused, this is a methodological point: a pipeline is reusable only if it is correct
at the scale a new user will run it.

The two hardest languages fail for an identifiable reason. In Fon and Ghomálá', most words are
attested in training with several spellings that differ in their tone marks, and the model
falls back on the most frequent spelling when the sentence calls for another (Section 5.6). The
complexity analysis of Section 6 is consistent with this account. More training text for these
languages, or text that records the context deciding the tone, is therefore a more promising
route than a larger model alone. On Yorùbá, ByT5-base reduced DER by 6%, but it did not change
the ranking of the languages.

The comparisons with other systems carry a measurement lesson. DER has no agreed definition
(Section 5.4), a single Unicode artifact in the references raised Ghomálá' CER by about half
(Section 5.1), and a model that rewrites base letters makes DER an upper bound (Section 4.3).
Scores for the same task can therefore differ across papers for reasons unrelated to the
models. The disagreement over whether LLMs outperform specialised models (Section 5.3) is easier
to settle when every system is scored by the same harness, with its skeleton violation rate
reported alongside its DER.

### 7.1 Limitations

**Synthetic benchmark.** AfriADR inputs were produced by stripping diacritics from clean text,
not collected as naturally undiacritized writing. Real user text may differ in spelling,
punctuation and partial diacritization, and the Bambara and Twi audit (Section 5.5) indicates
how far real corpora can depart from the benchmark. We did not evaluate on naturally
undiacritized text, so performance there is unknown in either direction.

**No human evaluation.** All scores are automatic metrics against one reference per sentence.
Where several written variants are acceptable, a reference-based score counts a legitimate
variant as an error, which biases the reported error rates upward. Speaker-led evaluation was
not conducted (Section 9.3).

**Few seeds for the joint model.** The joint model was lower in 14 of 15 language-seed pairs,
but the pairs are not independent. With the seed as the unit, three seeds cannot reach
conventional significance (p = 0.25 at best). The direction is consistent, and the size is
modest except for Wolof.

**Ewe variance.** The three Ewe seeds spread about ten times more than any AfriADR language
(standard deviation 0.075), so the Ewe estimate is far less precise than those of Table 2.

**Baselines.** The BiLSTM-CRF tagger was ahead of ByT5 on Fon in every seed, and we did not
establish why. The LLM baseline was one 4-bit quantized model with one zero-shot prompt. A
few-shot prompt or an unquantized model could narrow the gap, and we did not test either. The
diacritic precision results, which do not depend on the alignment limitation, bound how much of
the gap a scoring artifact can explain.

**Metric definitions.** The calibration of Section 5.4 matched one published source on
word-level metrics only. Our character-level scores are internally consistent but not shown to
be comparable to DER values defined differently elsewhere.

**Complexity analysis.** The analysis of Section 6 was retrospective, used our own aggregation
of the published metric definitions, and covered five languages, too few for significance.

**Language coverage.** ByT5-base was tested on Yorùbá only. Bambara and Twi could not be
evaluated: a well-diacritized Bambara source exists, but its licence is unresolved, and no
usable Twi source was found.

### 7.2 Future work

Four extensions follow directly from these limitations. The complexity profile can be tested as
a forecast: compute it for a language not yet trained, predict its DER band, then train. A
speaker-led evaluation on naturally undiacritized text would establish how the benchmark scores
transfer to real use. The LLM comparison can be extended to few-shot prompting and unquantized
models under the same harness, with the skeleton violation rate reported alongside DER. A
character-level edit-distance alignment would remove the harness limitation of Section 4.3.
Beyond these, the joint model can be extended to Ewe and to new languages through the same
configuration path, and Bambara can be added once its source licence is resolved.

---

## 8. Conclusion

Diacritic restoration for African languages once had statistical tools that covered many
languages, but neural work has rebuilt it one language at a time. AfriNorm returns byte-level
restoration to one open, extensible system. Under one evaluation protocol and five seeds, final
diacritic error rates on the five AfriADR languages ranged from 0.0602 to 0.387, and every seed
ranked the languages in the same order. One joint model for all five languages was lower than
the separate models for every language, by 5.1% on average, at no extra training cost. A
zero-shot 70B LLM was behind on all five languages. Ewe was added through configuration alone
and reached a DER of 0.645 over three seeds, while Bambara and Twi text in MAFAND-MT carried
almost no diacritic marks. In the two hardest languages, errors concentrate on words whose tone
marks vary across the training data. These results support treating byte-level restoration as
shared infrastructure for African languages, while its performance on naturally undiacritized
text remains untested.

---

## 9. Reproducibility, Data Availability, and Ethics

### 9.1 Data and code availability

Every number in this paper is computed from versioned result files by committed scripts. Tables
1 to 9 and the appendix tables are generated by `scripts/make_paper_tables.py`, and Figures 2 to
7 by `scripts/make_paper_figures.py`, from the files in `results/`. A test fails if a committed
table differs from what the script produces. The main sources are `results/train_5seed.json`
(Tables 2 and 9), `results/extra_runs_summary.json` (Tables 3, 4 and 7),
`results/bilstm_crf_baseline_3seed.json` and `results/zeroshot_llm/` (Table 5),
`results/reproduce_ayoola_yad.json` and `results/reproduce_ayoola_yad_nfd.json` (Table 6),
`results/mafand_diacritic_coverage.json` (Table 8) and `results/error_analysis.json`
(Section 5.6).

The code, configurations, result files and documentation will be released as a public
repository under the [ACE organisation] on GitHub ([repository URL]) before publication. The
trained models will be released as one public collection on Hugging Face ([collection URL]):
the three joint models (seeds 42 to 44) and ten per-language models (seeds 45 and 46 for each
AfriADR language), under the Apache-2.0 licence and crediting AfriADR. The default joint model
will be the one with the best validation score. No Ewe model is released, because none was
kept and MAFAND-MT is licensed for non-commercial use only. Neither the repository nor the
models are public at the time of submission.

The five-language benchmark data are available from the AfriADR dataset repository
(`huggingface.co/datasets/masakhane/AfriADR`). The Ewe, Bambara, and Twi language-extension
experiments use MAFAND-MT data from `github.com/masakhane-io/lafand-mt`. AfriNorm does not
redistribute either source corpus; its loaders retrieve or read the upstream data, and the
repository records the derived scores and analysis artifacts needed to audit the claims in this
paper.

### 9.2 Licensing

The AfriADR dataset card identifies the dataset licence as Apache-2.0. The MAFAND-MT repository
states that its MT dataset is licensed under Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0), while also warning that the French and English news texts from
which translations were produced have source-specific licences. The same repository contains
a top-level GPL-3.0 licence file but separately describes its Hugging Face-based implementation
code as Apache-2.0; because it does not reconcile those statements, we do not infer that either
software notice overrides the separately stated dataset terms. Users who redistribute or
repurpose MAFAND-MT-derived material must therefore review both the stated dataset licence and
any applicable source-text terms. AfriNorm's own code is licensed under Apache-2.0.

Bamádába, a strongly diacritized Bambara dictionary source identified during the extension
audit, was not incorporated into the released pipeline or any result reported here because its
repository provides no explicit reuse licence. No suitable consistently diacritized Twi source
was found. We report these as unresolved data-governance and data-availability constraints,
respectively, rather than treating accessible text as automatically reusable.

### 9.3 Ethics and community involvement

This study used existing publicly released text datasets and did not recruit participants,
interact with human subjects, or collect new private or sensitive personal data. No new human
annotation was conducted for this study. The project materials record no institutional ethics
review or approval; the authors will confirm with their institution and target journal before
submission whether a formal exemption or determination is required. The work evaluates
automatic restoration against corpus references; it does not evaluate how
speakers judge acceptable variants or how the system performs on naturally occurring user
text. Language-community members were not newly recruited to design or evaluate AfriNorm.
Community review and speaker-led evaluation are therefore necessary before treating the system
as validated for deployment, especially where multiple written variants may be legitimate.

### 9.4 Compute footprint

The committed artifacts that record elapsed time account for 37.8 GPU-hours. Of these, 17.3
hours predate the final experiments: 8.8 hours for the three-seed AfriADR runs on one A100 80GB
GPU per run, 4.3 hours for the first MAFAND-MT extension runs on a Tesla T4, 0.7 hours for an
earlier Ewe run on an A100 80GB, and 3.5 hours for partial early training on a Tesla T4. The
final experiments (seeds 45 and 46, the Ewe runs, ByT5-base and the joint model) took a further
20.5 hours on one A100 80GB. The BiLSTM-CRF baseline records 14.1 CPU-hours for the three-seed
comparison on a laptop, plus 2.2 hours for an earlier two-language run. Laptop wall-clock time
varied with machine load: the same Igbo configuration took 33 minutes for one seed and 104 for
another. These totals are a lower bound on development compute: complete timings were not
recorded for all smoke tests, failed or out-of-memory attempts, rescoring jobs, the external
checkpoint calibration run, or zero-shot LLM inference. Appendix A reports the per-language
times for the final result.

---

## References

**Verification note**: on 2026-10-19 every entry with a DOI was checked against its Crossref
record (authors, venue, volume, pages, year), and the arXiv entries against their arXiv pages.
Malema et al. (2022) has no Crossref record; its byline and journal follow the publisher page
as recorded on 2026-09-15, and its page range is still to be confirmed.

```bibtex
@article{abubakar2024hausa,
  author  = {Abubakar, Abdulqahar Mukhtar and Gupta, Deepa and Vekkot, Susmitha},
  title   = {Development of a diacritic-aware large vocabulary automatic speech recognition for Hausa language},
  journal = {International Journal of Speech Technology},
  volume  = {27},
  number  = {3},
  pages   = {687--700},
  year    = {2024},
  doi     = {10.1007/s10772-024-10111-x}
}

@inproceedings{adelani2022mafandmt,
  author    = {Adelani, David Ifeoluwa and Alabi, Jesujoba O. and Fan, Angela and Kreutzer, Julia and Shen, Xiaoyu and Reid, Machel and Ruiter, Dana and Klakow, Dietrich and Nabende, Peter and Chang, Ernie and others},
  title     = {A Few Thousand Translations Go a Long Way! Leveraging Pre-trained Models for African News Translation},
  booktitle = {Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies},
  pages     = {3053--3070},
  year      = {2022},
  doi       = {10.18653/v1/2022.naacl-main.223}
}

@article{ayoola2026automatic,
  author  = {Ayoola, Joshua I. and Olukanmi, Peter O.},
  title   = {Automatic Diacritization Models for a High-Population Low-Resource African Language (Yor{\`u}b{\'a})},
  journal = {Applied Sciences},
  volume  = {16},
  number  = {12},
  pages   = {6195},
  year    = {2026},
  doi     = {10.3390/app16126195}
}

@inproceedings{chen2024interplay,
  author    = {Chen, Wei-Rui and Adebara, Ife and Abdul-Mageed, Muhammad},
  title     = {Interplay of Machine Translation, Diacritics, and Diacritization},
  booktitle = {Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  pages     = {7559--7601},
  year      = {2024},
  doi       = {10.18653/v1/2024.naacl-long.420}
}

@inproceedings{cohen2026degree,
  author    = {Cohen, Adi and Pinter, Yuval},
  title     = {The Degree of Language Diacriticity and Its Effect on Tasks},
  booktitle = {Proceedings of the Third Workshop on Computation and Written Language (CAWL 2026), LREC 2026},
  pages     = {1--8},
  year      = {2026},
  doi       = {10.63317/3h3xz49xwjwv}
}

@inproceedings{cotosolano2026diacritic,
  author    = {Coto-Solano, Rolando and Li, Daisy and Teleginski Ferraz, Manoela and Sasse, Olivia and Krupka, Cha and Loaiciga, Sharid and Nicholas, Sally Akevai Tenamu},
  title     = {Diacritic Restoration for Low-Resource Indigenous Languages: Case Study with Bribri and Cook Islands M{\=a}ori},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  pages     = {3470--3483},
  year      = {2026},
  doi       = {10.63317/4c9samfkamqy}
}

@inproceedings{gorman2025diacritics,
  author    = {Gorman, Kyle and Pinter, Yuval},
  title     = {Don't Touch My Diacritics},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 2: Short Papers)},
  pages     = {285--291},
  year      = {2025},
  doi       = {10.18653/v1/2025.naacl-short.25}
}

@inproceedings{janssen2026udmorph,
  author    = {Janssen, Maarten},
  title     = {Advancing African {NLP}: {UDMorph} and {flexiPipe}},
  booktitle = {Proceedings of the 7th Workshop on African Natural Language Processing (AfricaNLP 2026)},
  pages     = {142--148},
  year      = {2026},
  doi       = {10.18653/v1/2026.africanlp-main.13}
}

@inproceedings{depauw2007automatic,
  author    = {De Pauw, Guy and Wagacha, Peter W. and de Schryver, Gilles-Maurice},
  title     = {Automatic Diacritic Restoration for Resource-Scarce Languages},
  booktitle = {Text, Speech and Dialogue (TSD 2007)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  pages     = {170--179},
  year      = {2007},
  doi       = {10.1007/978-3-540-74628-7_24}
}

@misc{gali2026yobyt5,
  author       = {Gali, Ahmad Samuel and Muhammad, Shamsuddeen Hassan},
  title        = {Yo-ByT5: Efficient and High-Fidelity Diacritic Restoration for Yor{\`u}b{\'a}},
  howpublished = {arXiv:2610.01634},
  year         = {2026},
  doi          = {10.48550/arXiv.2610.01634}
}

@article{jimoh2025bridging,
  author  = {Jimoh, Toheeb Aduramomi and De Wille, Tabea and Nikolov, Nikola S.},
  title   = {Bridging gaps in natural language processing for Yor{\`u}b{\'a}: A systematic review of a decade of progress and prospects},
  journal = {Natural Language Processing Journal},
  volume  = {13},
  pages   = {100194},
  year    = {2025},
  doi     = {10.1016/j.nlp.2025.100194}
}

@article{malema2022northernsotho,
  author  = {Malema, Gabofetswe Alafang and Motlhanka, Moffat and Okgetheng, Boago},
  title   = {Automatic Diacritic Restoration for Northern Sotho},
  journal = {International Journal of Computational Linguistics (IJCL)},
  volume  = {13},
  number  = {4},
  year    = {2022}
}

@misc{malik2026koshur,
  author       = {Malik, Haq Nawaz and Nissar, Nahfid and Iqbal, Faizan},
  title        = {Koshur Diacritizer: A Byte-Level Sequence-to-Sequence Model for Kashmiri Diacritic Restoration},
  howpublished = {arXiv:2606.15883},
  year         = {2026}
}

@inproceedings{naplava2018diacritics,
  author    = {N{\'a}plava, Jakub and Straka, Milan and Stra{\v{n}}{\'a}k, Pavel and Haji{\v{c}}, Jan},
  title     = {Diacritics Restoration Using Neural Networks},
  booktitle = {Proceedings of the Language Resources and Evaluation Conference (LREC 2018)},
  year      = {2018},
  doi       = {10.63317/4nbymfmstb9a}
}

@article{naplava2021bert,
  author  = {N{\'a}plava, Jakub and Straka, Milan and Strakov{\'a}, Jana},
  title   = {Diacritics Restoration using {BERT} with Analysis on {Czech} language},
  journal = {Prague Bulletin of Mathematical Linguistics},
  volume  = {116},
  number  = {1},
  pages   = {27--42},
  year    = {2021},
  doi     = {10.14712/00326585.013}
}

@inproceedings{nekoto2020participatory,
  author    = {Nekoto, Wilhelmina and others},
  title     = {Participatory Research for Low-resourced Machine Translation: A Case Study in African Languages},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2020},
  pages     = {2144--2160},
  year      = {2020},
  doi       = {10.18653/v1/2020.findings-emnlp.195}
}

@article{ogheneruemu2023diacritic,
  author  = {Ogheneruemu, Kingsley and Ajao, Jumoke F. and Isiaka, Abdulrafiu and Asahiah, Franklin O. and Orimogunje, Olumide K.},
  title   = {Diacritic Restoration for Yoruba Text with under dot and Diacritic Mark Based on LSTM},
  journal = {FUOYE Journal of Engineering and Technology},
  volume  = {8},
  number  = {3},
  year    = {2023},
  doi     = {10.46792/fuoyejet.v8i3.1020}
}

@inproceedings{ojo2025afrobench,
  author    = {Ojo, Jessica and Ogundepo, Odunayo and Oladipo, Akintunde and Ogueji, Kelechi and Lin, Jimmy and Stenetorp, Pontus and Adelani, David Ifeoluwa},
  title     = {AfroBench: How Good are Large Language Models on African Languages?},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  pages     = {19048--19095},
  year      = {2025},
  doi       = {10.18653/v1/2025.findings-acl.976}
}

@misc{olawole2024yad,
  author       = {Olawole, Akindele Michael and Alabi, Jesujoba O. and Sakpere, Aderonke Busayo and Adelani, David I.},
  title        = {YAD: Leveraging T5 for Improved Automatic Diacritization of Yor{\`u}b{\'a} Text},
  howpublished = {arXiv:2412.20218},
  year         = {2024}
}

@inproceedings{orife2018attentive,
  author    = {Orife, Iroro},
  title     = {Attentive Sequence-to-Sequence Learning for Diacritic Restoration of Yor{\`u}b{\'a} Language Text},
  booktitle = {Proceedings of Interspeech 2018},
  pages     = {2848--2852},
  year      = {2018},
  doi       = {10.21437/interspeech.2018-42}
}

@inproceedings{ansary2024unicode,
  author    = {Ansary, Nazmuddoha and Adib, Quazi Adibur Rahman and Reasat, Tahsin and Sushmit, Asif Shahriyar and Humayun, Ahmed Imtiaz and Mehnaz, Sazia and Fatema, Kanij and Rashid, Mohammad Mamun Or and Sadeque, Farig},
  title     = {Unicode Normalization and Grapheme Parsing of Indic Languages},
  booktitle = {Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  pages     = {17019--17030},
  year      = {2024},
  doi       = {10.63317/37suky3sqer9}
}

@article{scannell2011statistical,
  author  = {Scannell, Kevin P.},
  title   = {Statistical unicodification of {African} languages},
  journal = {Language Resources and Evaluation},
  volume  = {45},
  number  = {3},
  pages   = {375--386},
  year    = {2011},
  doi     = {10.1007/s10579-011-9150-3}
}

@article{siminyu2023consultative,
  author  = {Siminyu, Kathleen and Abbott, Jade and Túbọ̀sún, Kọ́lá and Anuoluwapo, Aremu and Sibanda, Blessing K. and Yeboah, Kofi and Adelani, David and Mokgesi-Selinga, Masabata and Apina, Frederick R. and Mthembu, Angela Thandizwe and Ramkilowan, Arshath and Oladimeji, Babatunde},
  title   = {Consultative engagement of stakeholders toward a roadmap for African language technologies},
  journal = {Patterns},
  volume  = {4},
  number  = {8},
  pages   = {100820},
  year    = {2023},
  doi     = {10.1016/j.patter.2023.100820}
}

@article{stankevicius2022correcting,
  author  = {Stankevi{\v{c}}ius, Lukas and Luko{\v{s}}evi{\v{c}}ius, Mantas and Kapo{\v{c}}i{\=u}t{\.e}-Dzikien{\.e}, Jurgita and Briedien{\.e}, Monika and Krilavi{\v{c}}ius, Tomas},
  title   = {Correcting Diacritics and Typos with a {ByT5} Transformer Model},
  journal = {Applied Sciences},
  volume  = {12},
  number  = {5},
  pages   = {2636},
  year    = {2022},
  doi     = {10.3390/app12052636}
}

@inproceedings{toyin2026llms,
  author    = {Toyin, Hawau Olamide and Magdy, Samar Mohamed and Aldarmaki, Hanan},
  title     = {Are {LLMs} Good Text Diacritizers? An {Arabic} and {Yoruba} Case Study},
  booktitle = {Proceedings of the Language Resources and Evaluation Conference (LREC 2026)},
  pages     = {580--589},
  year      = {2026},
  doi       = {10.63317/5cm5exvnmd9r}
}
```

---

## Appendices

### Appendix A: Hyperparameters and training configuration

Model: `google/byt5-small` (300M parameters), `max_length=512` for both input and target on
every language in Table 2, fine-tuned per language or jointly (Section 4.5). Optimizer, learning-rate
schedule, and warmup are Hugging Face `Seq2SeqTrainingArguments` defaults (`adamw_torch`, linear
decay, zero warmup steps, zero weight decay) — none of these were overridden for this paper's
results. Checkpoint evaluation and saving both run every epoch (`eval_strategy="epoch"`,
`save_strategy="epoch"`), with the single best checkpoint kept per run
(`load_best_model_at_end=True`, `save_total_limit=1`).

| Hyperparameter | Value |
|---|---|
| Base model | `google/byt5-small` (`google/byt5-base` for the Yorùbá comparison of Section 5.2) |
| Max sequence length (input and target) | 512 |
| Epochs | 5 (10 for the Ewe extension result, Section 5.5) |
| Train / eval batch size | 8 / 8 |
| Learning rate | 5e-4 |
| Optimizer | AdamW (`adamw_torch`, HF default) |
| LR schedule | Linear decay, no warmup (HF default) |
| Weight decay | 0.0 (HF default) |
| Checkpoint selection metric | Evaluation-time CER (Section 4.4); for the joint model, the unweighted mean of per-language CER (Section 4.5) |
| Mixed precision | `bf16` (A100) |
| Seeds | 42 to 46 per language; 42 to 44 for the joint model, ByT5-base and Ewe |
| Hardware | 2x A100 80GB, single GPU per run (`CUDA_VISIBLE_DEVICES`) |
| `torch` / `transformers` / `accelerate` | 2.10.0+cu128 / 5.0.0 / 1.13.0 |

Wall-clock per seed varied by language with training-set size (Table 1): `bbj` averaged 15.7
minutes per seed, `ibo` 30.9, `fon` 36.3, `wol` 36.8, and `yor` 56.3 (mean of seeds 42 to 44,
`results/train_3seed.json`). One joint run took 168 to 172 minutes, and one ByT5-base Yorùbá run
77 minutes (`results/extra_runs_summary.json`).

### Appendix B: Full metric results

Table 2 reports DER, CER, diacritic F1 and SVR. Table B1 reports the remaining metrics of
Section 4.3 in the same form, as the mean and sample standard deviation over seeds 42 to 46.
Diacritic recall equals $1 - \text{DER}$ by construction (Section 4.3) and is listed for
completeness.

**Table B1: Remaining metrics, per-language ByT5-small, five seeds. Generated by `scripts/make_paper_tables.py` (`paper_tables/appendix_b_all_metrics.md`).**

| Language | WER | WDER | BLEU | ChrF | Diacritic precision | Diacritic recall |
|---|---:|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0551 $\pm$ 0.0008 | 0.0865 $\pm$ 0.0026 | 87.71 $\pm$ 0.19 | 94.90 $\pm$ 0.08 | 0.919 $\pm$ 0.003 | 0.940 $\pm$ 0.003 |
| Wolof (`wol`) | 0.0427 $\pm$ 0.0005 | 0.0947 $\pm$ 0.0029 | 93.16 $\pm$ 0.08 | 97.20 $\pm$ 0.03 | 0.921 $\pm$ 0.003 | 0.913 $\pm$ 0.003 |
| Yorùbá (`yor`) | 0.140 $\pm$ 0.001 | 0.145 $\pm$ 0.001 | 72.33 $\pm$ 0.18 | 86.19 $\pm$ 0.10 | 0.905 $\pm$ 0.001 | 0.905 $\pm$ 0.001 |
| Fon (`fon`) | 0.314 $\pm$ 0.003 | 0.337 $\pm$ 0.004 | 44.42 $\pm$ 0.32 | 70.16 $\pm$ 0.15 | 0.699 $\pm$ 0.002 | 0.670 $\pm$ 0.003 |
| Ghomálá' (`bbj`) | 0.616 $\pm$ 0.018 | 0.419 $\pm$ 0.005 | 33.03 $\pm$ 2.20 | 68.19 $\pm$ 1.23 | 0.595 $\pm$ 0.026 | 0.613 $\pm$ 0.008 |

### Appendix C: Zero-shot LLM prompt template

The exact template used for the zero-shot Llama 3.3 70B baseline in Section 5.3, filled with
each test sentence's language name and undiacritized text (`scripts/zeroshot_llm/zeroshot_llm.py`;
the same template is stored with each language's scores in `results/zeroshot_llm/`):

```
You will be given a sentence in {language_name}, written without diacritical marks (accents,
tone marks, and other combining marks above or below letters).
Restore the sentence to its fully diacritized form: add every diacritic mark a native speaker
of {language_name} would expect, without changing, adding, or removing any base letters,
words, or punctuation.
Respond with ONLY the restored sentence -- no explanation, no quotation marks, no extra
commentary.

Undiacritized sentence: {text}
```

No in-context examples were included; each test sentence was sent as a single independent
request.

### Appendix D: NFC-normalization ablation (`bbj`)

Referenced from Section 3. Isolates the effect of Unicode NFC normalization from an unrelated
decoding fix applied in the same development phase, on `bbj`, the language later found to have
the majority of its training rows stored in decomposed form (`PHASE1_TRAINING_RESULTS.md`).
This ablation predates the multi-seed protocol of Section 4.4 and uses a single training run, so
its absolute DER differs from Table 2's final `bbj` result; it isolates normalization's own
effect size only.

| Configuration | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| Without NFC normalization | 0.391 | 0.117 | — |
| With NFC normalization | 0.386 | 0.115 | 0.618 |

### Appendix E: Skeleton projection and the whitespace artifact

Seeds 45 and 46 saved each model's raw output as well as its projected output, so the effect of
skeleton projection (Section 3) can be read directly. Table E1 reports CER both ways, before and
after collapsing all whitespace to one plain space. Projection lowered CER for Wolof, Yorùbá and
Fon, where the raw output occasionally changed base letters. For Ghomálá', projection raised CER
from 0.116 to 0.128, because the projected output keeps the input's plain spaces while 3,999
reference spaces are no-break spaces (U+00A0). With whitespace collapsed, the two outputs score
almost the same (0.0872 and 0.0879). DER, WDER and diacritic F1 skip whitespace and are
unaffected (`results/projection_on_off.json`).

**Table E1: CER with and without skeleton projection, means of seeds 45 and 46. Generated by `scripts/make_paper_tables.py` (`paper_tables/appendix_projection.md`).**

| Language | CER, projected | CER, unprojected | CER projected, whitespace collapsed | CER unprojected, whitespace collapsed | U+00A0 in test references |
|---|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0138 | 0.0138 | 0.0138 | 0.0138 | 0 |
| Wolof (`wol`) | 0.0084 | 0.0239 | 0.0073 | 0.0233 | 233 |
| Yorùbá (`yor`) | 0.0484 | 0.0524 | 0.0484 | 0.0525 | 0 |
| Fon (`fon`) | 0.0847 | 0.107 | 0.0848 | 0.107 | 3 |
| Ghomálá' (`bbj`) | 0.128 | 0.116 | 0.0872 | 0.0879 | 3,999 |

Means of seeds 45 and 46.

### Appendix F: Error analysis by word group

Table F1 reports the word-level error analysis of Section 5.6 for all five languages
(`results/error_analysis.json`, produced by `scripts/error_analysis.py`). A word is a whitespace
token, so punctuation and capitals create separate forms. With punctuation stripped and text
lower-cased, the unseen share of Ghomálá' words falls from 16.5% to 13.6%, and the ordering of
the groups is unchanged. The most frequent spelling breaks ties by first appearance, which
affects 3.4% of the Ghomálá' several-spelling words.

**Table F1: Word groups by how the undiacritized form appeared in training, means of seeds 45 and 46. Generated by `scripts/make_paper_tables.py` (`paper_tables/appendix_error_analysis.md`).**

| Language | Unseen: share / error rate | One spelling: share / error rate | Several spellings: share / error rate | Share of errors on several-spelling words | Several-spelling words needing a non-majority spelling | Correct when the reference is the most frequent / a less frequent spelling |
|---|---:|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 11% / 11.1% | 40% / 2.6% | 50% / 6.6% | 60% | 8% | 98.9% / 30.9% |
| Wolof (`wol`) | 10% / 12.0% | 74% / 1.0% | 16% / 7.4% | 38% | 8% | 97.4% / 36.4% |
| Yorùbá (`yor`) | 13% / 37.0% | 19% / 9.4% | 68% / 11.0% | 53% | 19% | 97.0% / 54.2% |
| Fon (`fon`) | 13% / 36.7% | 15% / 20.8% | 72% / 32.6% | 75% | 36% | 93.1% / 20.9% |
| Ghomálá' (`bbj`) | 17% / 51.5% | 13% / 26.7% | 71% / 35.1% | 67% | 34% | 88.2% / 20.4% |

Means of seeds 45 and 46. Word = whitespace token (see scripts/error_analysis.py).
