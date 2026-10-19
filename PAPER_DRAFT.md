# AfriNorm — paper draft

Working draft, written section by section per `PAPER_OUTLINE.md`'s suggested drafting order.
This file holds real prose; `PAPER_OUTLINE.md` stays as the structural map and source-mapping
reference. Placeholder sections are marked `[TODO]`.

**Title:** AfriNorm: A Reusable, Config-Driven Toolkit for Diacritic Restoration in African Languages

## Authors and Affiliations

[PLACEHOLDER — fill in before submission]

Author One$^{1}$, Author Two$^{1}$, Author Three$^{2}$

$^{1}$ Affiliation One, City, Country
$^{2}$ Affiliation Two, City, Country

Corresponding author: name@example.com

## Keywords

diacritic restoration, low-resource NLP, African languages, byte-level sequence-to-sequence
models, ByT5, config-driven infrastructure, AfriADR, multi-seed evaluation, complexity profiling

## Abstract

Many African languages mark tone and vowel quality with diacritics, yet most digital text in many
of these languages is written without them. Earlier statistical tools restored diacritics for
many African languages with a single method. The neural systems developed since then each target
one language, and their published scores rest on different test sets and metric definitions. We
present AfriNorm, a configuration-driven package that fine-tunes the byte-level model ByT5-small
separately for each language. A language is added through a configuration file and a data loader,
without changes to training or evaluation code. We evaluated AfriNorm on the five AfriADR
languages under one protocol: three seeds, nine metrics and calibration against a published
evaluation. Final diacritic error rates ranged from 0.060 for Igbo to 0.389 for Ghomálá', and no
seed standard deviation exceeded 0.004. The calibration agreed within 10% on word-level metrics
but differed by a factor of about three on character-level ones. The unchanged code extended to
Ewe, where the error rate fell from 1.0 to 0.634 in a single seed. It did not extend to Bambara
and Twi, whose source text carried almost no diacritic marks. A retrospective complexity analysis
was consistent with the ranking but not statistically significant across five languages. All
scores were obtained on mechanically stripped input, not on naturally undiacritized text.

---

## 1. Introduction

Many African languages are written with diacritics, such as tone marks, underdots and accents,
that carry meaning. In Yorùbá, "Sugbon sibesibe, Mama o gbagbo" and its diacritized form,
"Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́", are different sentences to a reader and to a model. A
keyboard without Yorùbá support produces only the first. In Hausa, removing diacritics increases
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
alongside translation and reports no released implementation (Chen et al., 2024). Evaluation is
fragmented in the same way. Published systems are scored on different test sets and with
different metric definitions, so their numbers are not directly comparable (Section 5.4). What is
missing for African languages is a reusable neural implementation to which a language can be
added without new code, together with one evaluation protocol applied to every language.

This paper presents AfriNorm, a package that fine-tunes ByT5-small separately for each language
from a configuration file and a data loader. The system contribution is the package itself. Its
training and evaluation code stayed unchanged when a second corpus, MAFAND-MT, was added for
three further languages. The evaluation contribution is one protocol applied to all five AfriADR
languages. It uses three seeds and nine metrics, reports a skeleton violation rate with every
score, and calibrates the harness against a published evaluation. The analysis contribution
applies the diacritic complexity measures of Cohen and Pinter (2026) to the five languages, after
training, to test whether they are consistent with the observed difficulty ranking. Sections 3 to
6 present these in turn, and Section 7 discusses what the results do and do not establish.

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
how restoration and translation affect each other and reports no released implementation.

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
includes no African language. The multilingual neural study reports no released implementation.
To our knowledge, no existing implementation lets a new African language be added to a byte-level
model through configuration alone and scores every language under one protocol. AfriNorm
addresses that combination, although none of its individual components is new.

---

## 3. System Design

AfriNorm treats diacritic restoration as a byte-level sequence-to-sequence task and fine-tunes
ByT5-small (300M parameters) independently per language; the package also supports swapping in
ByT5-base for a higher-resource language, though we do not evaluate that configuration in this
paper (Section 7). Byte-level input and output, rather than a subword
vocabulary, is the single architectural choice that makes the rest of this section possible.
It requires no language-specific vocabulary or tokenizer: every script this benchmark covers,
including combining diacritic marks, is representable as UTF-8 bytes with no out-of-vocabulary
risk, so adding a language never requires extending or retraining a tokenizer. It performs well
under exactly the data conditions this benchmark presents — a few thousand sentence pairs per
language rather than billions of tokens — where massively multilingual subword models have been
shown to underperform (Coto-Solano et al., 2026). It is also the architecture the most recent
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

Two further constraints are enforced in code rather than left as hoped-for model behavior,
following a failure mode this literature has documented explicitly. At inference, output is
constrained to a skeleton-preserving projection: the model's output is aligned to the input on
base letters, and a diacritic mark is kept only where that alignment holds, so the model may add,
remove, or change a diacritic mark but can never alter a base letter that was already correct.
Malik et al. (2026) build the identical constraint into their Kashmiri system under the same
name, after observing that an unconstrained byte-level model can otherwise silently corrupt
words that were already correct. Before training, all text is normalized to Unicode's
composed form (NFC): without this step, a visually identical character can be represented by two
different byte sequences depending on whether it arrives precomposed or as a base letter plus a
combining mark, silently splitting one character into two distinct training targets. Reasat et
al. (2023) document the same precompose-versus-decompose ambiguity for Indic abugida scripts;
we confirmed it was directly relevant here rather than assuming so, finding that one of the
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

> **[FIGURE PLACEHOLDER — Figure 2: pipeline architecture diagram]**
> **What to draw:** A left-to-right flow diagram with five stages, each drawn once with the
> language-specific parts visually separated from the shared parts. (1) *Config* — a YAML file
> icon labeled with `diacritic_inventory`, `source_corpus`, `skeleton_preserving` (the per-language
> input). (2) *Loader* — a box labeled `load_split(language, split)`, with two arrows feeding it:
> `afriadr` (paired by construction) and `mafand_mt` (strip-then-pair). (3) *Preprocessing* —
> NFC normalization. (4) *ByT5 fine-tune + skeleton-preserving projection* — one box, annotation
> "base letters immutable". (5) *Eval harness* — outputs the metric set of Section 4.3.
> **Purpose:** makes the system contribution (config + loader, no pipeline code) visual — the diagram
> should read as "swap the config and loader, everything else is identical".
> **How to produce:** hand-drawn (TikZ/draw.io/matplotlib patches), not generated from data.
> Aim for a single-column figure.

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

We fine-tune ByT5-small (300M parameters), a byte-level sequence-to-sequence model, on each
language independently. Training runs for 5 epochs per seed (10 for the Ewe extension result,
Section 5.5) with a batch size of 8, learning rate 5e-4, and mixed-precision training (`bf16`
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
noise. We train each language with three
seeds (42, 43, 44) and report the mean and sample standard deviation across seeds. Within each
seed, we select the best checkpoint by evaluation-time CER rather than validation loss:
on an imbalanced byte-level vocabulary, where the large majority of bytes (base letters) are
almost always predicted correctly and only the diacritic marks are genuinely hard, loss and
diacritic-restoration quality can diverge, and a loss-selected checkpoint is not guaranteed to
be the one that best restores diacritics. One detail of this selection step is worth stating
for reproducibility: the CER used to rank checkpoints is computed on the decoder's raw
validation output, before the skeleton-preserving projection of Section 4.2 is applied, whereas
all test-set scores in Section 5 are computed after it. The two agree whenever the model already
preserves the skeleton, which the near-zero violation rates in Table 2 show is the norm here,
but they are not identical by construction.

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

> **[FIGURE PLACEHOLDER — Figure 3: main-result bar chart]**
> **What to draw:** Horizontal bar chart of final DER, one bar per language, sorted best→worst
> (ibo → bbj), with ±1 std error bars across the 5 seeds. Optionally overlay the five per-seed
> values as small dots on each bar — the seeds are tight enough that the dots will sit inside
> the error bars, which is itself a nice visual argument for the ranking being real.
> **Data:** `results/train_5seed.json` — per-language mean/std and the five
> per-seed DERs under each seed key. Identical to Table 2 columns 1-2; the figure adds the
> per-seed spread Table 2 cannot show.
> **Caption draft:** "Final DER by language, mean across seeds 42-46 (error bars ±1 std;
> dots = individual seeds). Cross-seed variance is small relative to the between-language gaps."

### 5.2 One model for all five languages

We trained one ByT5-small model on all five languages at once (Section 4.5) and compared it with
the separate per-language models of Section 5.1. Both used the same training examples, five
epochs and the same seeds (42, 43 and 44). Table 3 reports the result.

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

Table 5 compares AfriNorm with two baselines scored by the same evaluation harness. The first is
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

> **[FIGURE PLACEHOLDER — Figure 4 (optional): baseline comparison chart]**
> **What to draw:** Grouped bar chart, languages on x-axis, three bars per language:
> per-language ByT5 and joint ByT5 (with error bars), BiLSTM-CRF (three seeds, error bars), zero-shot
> Llama 3.3 70B. Log-scale y is worth considering —
> the LLM bars (0.39-0.89) vs ByT5 (0.06-0.39) span an order of magnitude.
> **Data:** `paper_tables/table3_baselines.md` (from `results/train_5seed.json`,
> `results/extra_runs_summary.json`, `results/bilstm_crf_baseline_3seed.json`);
> LLM = `results/zeroshot_llm/zeroshot_llm_<lang>_ibnzterrell__Meta-Llama-3.3-70B-Instruct-AWQ-INT4.json`
> (`der` field). All already in Table 5.
> **Purpose:** makes the "purpose-built beats zero-shot LLM" finding visible at a glance —
> currently it is only numbers in a table. Optional because Table 5 carries the same information;
> include only if the paper needs the page-filler or the journal likes charts.
> **Caption draft:** "DER by approach. The zero-shot LLM bar is an upper bound under the
> harness limitation of Section 4.3 (skeleton violation rates 0.57-0.83)."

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

Beyond AfriADR's five languages, we test the pipeline's config-driven extensibility (Section 3)
on three further languages sourced from MAFAND-MT: Ewe, Bambara, and Twi. Extending to a new
data source required no changes to the training or evaluation pipeline itself — only a new
per-language config and a data loader matching the existing `load_split(lang, split)`
interface, which we take as the direct empirical test of this paper's system contribution.

**Ewe.** A first training pass, using the same protocol as Section 4.2 but with the project's
then-default validation-loss checkpoint selection, produced a modest improvement (DER
1.0 $\to$ 0.870). A second pass changed two things at once: it applied the CER-based checkpoint
selection introduced in Section 4.4, and it increased the epoch budget from 5 to 10. The epoch
increase was fixed before the run, not tuned. Its aim was to give Ewe at least the
diacritic-bearing exposure of the smallest AfriADR language, `bbj`, whose text is fully
diacritized: $2{,}232 \times 5 = 11{,}160$ example-epochs. The estimate behind it took the share
of sentences carrying a diacritic from the Ewe test split (63%), giving
$11{,}160 / (2{,}026 \times 0.63) \approx 8.7$ epochs, rounded up to 10. The training split,
measured afterwards, has a lower share: 1,035 of its 2,026 sentences (51%) carry a diacritic.
Ten epochs therefore gave Ewe $1{,}035 \times 10 = 10{,}350$ diacritic-bearing example-epochs,
about 93% of `bbj`'s rather than slightly more; full parity would have needed about 10.8 epochs.
This second pass produced a
substantially stronger result: DER 1.0 $\to$ **0.634**, a 27% relative improvement over the
first pass and a 37% reduction from the no-op baseline. Because the two changes were applied
together, this single run cannot attribute the gain between checkpoint selection and the
longer budget; isolating them is a one-run ablation left as future work (Section 7). The Ewe
result is also a single seed, unlike Table 2, and should be read with that in mind.

**Bambara and Twi.** Neither language produced a usable DER, and an audit of the test data
explains why. The harness counts a diacritic only where a combining mark attaches to a base
letter. Letters such as ɛ, ɔ, ɲ and ŋ are base letters in their own right, so they are neither
stripped from the input nor scored. By this definition the Bambara test split contains no
diacritic marks, and its training split contains five across 3,013 sentences. With no marked
positions to score, DER is undefined; the harness reports it as 0.0 both before and after
training. The stripped input still differs from the reference in 14% of Bambara test sentences,
but only because non-breaking spaces become plain spaces. Twi is nearly as sparse. Its test
split contains one marked letter across 1,500 sentences, so its DER of 1.0 before and after
training records a single missed mark. Its training split contains 118 marked letters across
3,337 sentences. Figure 5 compares the share of test sentences carrying a diacritic across all
eight languages. Neither language therefore tests diacritic restoration on this corpus. We
report this as a finding about the data available to the field: a corpus that is nominally
diacritic-capable does not guarantee usable training signal. Section 7 returns to it as
evidence for this paper's fragmentation argument, and auditing this assumption before training
is itself a small, reusable contribution of this work.

> **[FIGURE PLACEHOLDER — Figure 5: diacritic coverage by corpus]**
> **What to draw:** A single bar chart — "fraction of test examples carrying at least one
> diacritic mark" — with bars for all eight languages evaluated: the five AfriADR languages
> (~1.0 by construction; showing this explicitly is the point — it exposes the benchmark's
> synthetic assumption) plus `ewe`, `bam`, `twi` from MAFAND-MT. The `bam` (0.0) and `twi`
> (0.0007) bars against a row of 1.0s tells the whole Section 5.5 story in one image.
> **Data:** AfriADR: always-diacritized by construction (Table 1 text). MAFAND-MT fractions:
> `fraction_sentences_with_marks` for each test split in
> `results/mafand_diacritic_coverage.json` (`ewe` 0.628, `bam` 0.0, `twi` 0.0007), written by
> `scripts/mafand_diacritic_coverage.py` with the same letter-unit decomposition DER uses. Do
> not use `fraction_test_examples_with_zero_diacritics` from `results/train_ext.json`: it
> measures whether the stripped input equals the reference, which for `bam` differs only
> through whitespace.
> **Caption draft:** "Fraction of held-out examples containing at least one diacritic mark.
> AfriADR is fully diacritized by construction. The MAFAND-MT text for Bambara and Twi carries
> almost no marks, the data finding behind the Bambara and Twi results."

---

## 6. Complexity Profiling

Section 5.1 shows that final restoration quality varies substantially across languages, from
`ibo`'s DER of 0.060 to `bbj`'s 0.389. Cohen & Pinter (2026) propose a corpus-level,
information-theoretic framework for quantifying how strongly a writing system depends on its
diacritics, and show that the resulting metrics predict restoration difficulty across fifteen
languages. We apply this framework to the five AfriADR languages to test whether it explains
the difficulty gradient already observed in Section 5.1.

Two caveats govern how this section should be read, and we state them first. The framework's
intended use is as a pre-registered prediction, computed before training to forecast
per-language difficulty rather than to explain it after the fact. On this project's actual
timeline, a more urgent decoding-constraint investigation (Section 4.2) took priority, and this
analysis was run after final results were already known. What follows is therefore a
retrospective consistency check, not a validated prediction. Second, the framework's published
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
fraction of letters that carry a mark at all. Table 7 reports all four metrics alongside each
language's final DER from Section 5.1, and Figure 6 plots them against DER.

**Table 7: Complexity metrics and final DER**

| Language | DER | RS | DTS | DSS | Density |
|---|---:|---:|---:|---:|---:|
| `ibo` | 0.060 | 0.259 | 0.007 | 2.105 | 0.120 |
| `wol` | 0.085 | 0.255 | 0.029 | 1.742 | 0.059 |
| `yor` | 0.094 | 1.086 | 0.572 | 2.254 | 0.454 |
| `fon` | 0.330 | 0.772 | 0.326 | 2.506 | 0.265 |
| `bbj` | 0.389 | 0.743 | 0.334 | 2.340 | 0.229 |

We compute Spearman rank correlation between each metric and the multi-seed DER from Table 2. DSS
correlates most strongly with DER ($\rho = 0.8$), followed by DTS ($\rho = 0.7$), with RS and
density tied at $\rho = 0.5$. With five languages, none of these reaches conventional
significance: the exact two-sided permutation $p$-values are 0.13 (DSS), 0.23 (DTS), and 0.45
(RS, density). The *ordering* of the four correlations nonetheless matches Cohen & Pinter's own
finding that structural surprisal is the strongest predictor for multi-diacritic scripts, and
every correlation is stronger against the multi-seed DERs than against the earlier single-seed
results mentioned in Section 5.1, consistent with that section's argument that the multi-seed
result is the more reliable signal to explain.

Two languages illustrate a plausible mechanism behind this correlation. `bbj` has both the
highest DSS of the five languages and the smallest training set (Table 1), suggesting that its
weak result reflects a combination the framework predicts should be difficult: a large space of
structurally possible diacritic forms per base letter, paired with too little data to learn
which form applies where. `ibo`, at the opposite end, has by far the lowest DTS (0.007 bits,
near-deterministic given the base letter) alongside the largest training set, a combination
the framework predicts should be easy and that matches `ibo`'s status as the strongest-
performing language in Section 5.1.

Given the two caveats that open this section and the $p$-values above, we treat the correlation
as a plausible mechanism consistent with the observed ranking, not as a validated predictor.
Applying the framework as a true pre-registered prediction to a language not yet trained —
computing its profile first, forecasting its DER band, then training — is the direct test, and
is left as future work.

> **[FIGURE PLACEHOLDER — Figure 6: complexity vs. DER scatter]**
> **What to draw:** A 1×2 (or 2×2) panel of scatter plots, one per complexity metric on the
> x-axis (DSS is the must-have panel; DTS second; RS and density optional), final multi-seed
> DER on the y-axis. Five points per panel, each labeled with its ISO code — with n=5 the
> labels are mandatory, anonymous dots would hide which language drives the correlation.
> Do **not** draw a fitted regression line; with p-values of 0.13-0.45 a trendline would
> overstate. The honest visual is "the points happen to rank-order the same way".
> **Data:** complexity metrics = `COMPLEXITY_PROFILE.md` / `results/` complexity output
> (Table 7 columns); DER = `results/train_3seed.json`.
> **Caption draft:** "Diacritic-system complexity vs. final DER across the five AfriADR
> languages (n = 5; Spearman ρ = 0.8 for DSS, exact permutation p = 0.13 — suggestive, not
> significant). Point labels are ISO codes."

---

## 7. Discussion

Section 3 demonstrates the paper's system contribution empirically rather than by assertion: the
AfriADR-to-MAFAND-MT swap in Section 5.5 required no change to training or evaluation code,
only a new loader and per-language configurations. A second, less visible piece of evidence
points the same direction. Producing a trustworthy multi-seed result at the scale Section 4.4
describes surfaced infrastructure defects invisible at smaller scale: a checkpoint-selection
step silently truncated at a small fixed length regardless of a language's real target length,
a tokenizer performance defect that only manifested on a full-size evaluation set, and a
padding sentinel handled correctly for one array but not a structurally identical second one.
None of these were visible in small-scale testing; all were found only once the pipeline was
run at the scale its results are actually reported at. We read this less as an engineering
footnote than as a methodological point specific to a reusability claim: a pipeline is only as
reusable as it is correct at the scale a new user will actually run it, and testing at a smaller
scale than that is not sufficient evidence of either property.

Several limitations bound what the results in Section 5 and Section 6 establish. The reported
numbers are automatic-metric scores against a synthetic benchmark: AfriADR's undiacritized
inputs are produced by mechanically stripping diacritics from already-clean text, not collected
as naturally occurring undiacritized writing. Section 5.5's Bambara and Twi finding is direct
evidence that real text not built for this task can behave very differently from this synthetic
condition, and the AfriADR numbers in Section 5.1 have not been separately validated against
real user text of that kind. Section 5.4 shows that DER itself has no single standardized
definition across this literature; our numbers are internally consistent and calibrated against
one published result, but are not guaranteed comparable to every DER number reported elsewhere
under a different definition. Section 6's complexity-profiling correlation is retrospective
rather than pre-registered, uses our own corpus-level aggregation of the published metric
definitions, and is computed over five languages — too few for any correlation to reach
significance; we treat it as a plausible mechanism consistent with the observed difficulty
ranking, not as a validated predictor.

The system as evaluated trains one independent model per language rather than a single joint
multilingual model. A shared model, trained across languages with a language tag prepended to
its input, is a stronger test of this paper's "one system, not one model per language" framing
than five independent fine-tunes, and may specifically help the two smallest languages in
Table 1, Fon and Ghomálá', where training data is scarcest. We did not train this variant and
leave it as the most direct next test of the paper's own thesis. Two smaller experiments would
also tighten specific claims made above: a matched-seed BiLSTM-CRF run, so that the `ibo` near-tie
in Table 5 can be tested rather than eyeballed, and a single additional Ewe run with CER-based
selection at 5 epochs, to separate the two changes Section 5.5 applied together. Similarly, AfriNorm's config
supports substituting ByT5-base for ByT5-small on a higher-resource language, but we did not run
that configuration here, so whether the larger model changes the difficulty ranking in Section
5.1 or Section 6 remains untested rather than negative evidence either way. Separately, the language-
extension result in Section 5.5 is incomplete by design rather than by oversight: Bambara has a
real, well-diacritized candidate source, but its licensing terms are unresolved, and no usable
Twi source was found at all despite checking every candidate we could locate. Both remain open
rather than solved, and we report that honestly rather than omitting the two languages
entirely.

---

## 8. Conclusion

Diacritic restoration for African languages once had statistical tools that covered many
languages, but neural work has rebuilt it one language at a time. AfriNorm returns byte-level
restoration to a shared implementation. A second corpus and three further languages were added
without changes to the training or evaluation code. Under one protocol, final diacritic error
rates on the five AfriADR languages ranged from 0.060 to 0.389, with seed standard deviations of
0.004 or less. Calibration against one published evaluation agreed within 10% on word-level
metrics but differed by a factor of about three on character-level ones. Ewe improved from an
error rate of 1.0 to 0.634 in a single seed. Bambara and Twi text in MAFAND-MT carried almost no
diacritic marks, so neither language could be evaluated. A complexity analysis run after training
was consistent with the observed ranking but, with five languages, not statistically significant.
These results support treating byte-level restoration as shared infrastructure for African
languages, while its performance on naturally undiacritized text remains untested.

---

## 9. Reproducibility, Data Availability, and Ethics

### 9.1 Data and code availability

AfriNorm is developed at `github.com/atwine/afrinorm`. The repository is private at the time of
writing and will be made public no later than submission. Every result reported in this paper
is a committed, versioned artifact in that repository rather than a number available only on
request: Table 1 and Table 2 correspond directly to `results/train_3seed.json`, Table 5 to
`results/bilstm_crf_baseline.json` and `results/zeroshot_llm/`, Table 6 to
`results/reproduce_ayoola_yad.json`, the Ewe result in Section 5.5 to
`results/train_ext_t14.json`, the Bambara and Twi results there to `results/train_ext.json` and
`results/mafand_diacritic_coverage.json`, and Table 7 to `COMPLEXITY_PROFILE.md`. The package installs from
source (`pip install -e .`) as of this writing; a PyPI release (`pip install afrinorm`) and
HuggingFace model and dataset cards for each trained checkpoint are planned but not yet
published. Citation guidance, including a machine-readable `CITATION.cff` file, is tracked as a
release-blocking task separate from this submission.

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

The committed artifacts that record elapsed time account for 17.3 GPU-hours: 8.8 hours for the
final three-seed AfriADR runs on one A100 80GB GPU per run, 4.3 hours for the first MAFAND-MT
extension runs on a Tesla T4, 0.7 hours for the improved Ewe run on an A100 80GB, and 3.5 hours
for earlier partial Phase 1 training on a Tesla T4. The BiLSTM-CRF baseline records a further
2.2 CPU-hours. These totals are a lower bound on development compute: complete timings were not
recorded for all smoke tests, failed or out-of-memory attempts, rescoring jobs, the external
checkpoint calibration run, or zero-shot LLM inference. Appendix A reports the per-language
times for the final result.

---

## References

**Verification note**: every entry below was checked against a real search result (title,
authors, venue) before inclusion — none were reconstructed from memory. Malema et al. (2022) on
Northern Sotho, previously flagged here as unverified, is now confirmed: "Automatic Diacritic
Restoration for Northern Sotho," *International Journal of Computational Linguistics* 13(4),
2022, by Gabofetswe Alafang Malema, Moffat Motlhanka, and Boago Okgetheng (all University of
Botswana, Dept. of Computer Science) — cross-checked against the paper's own abstract (which
independently matches the rule-based, morphological-analyzer-plus-diacritic-dictionary
description already in Section 2), the authors' DBLP and ACL Anthology profiles, and their prior
co-authored Setswana NLP work. One residual gap: the exact page range could not be confirmed
because the publisher's site (cscjournals.org) blocks automated access; the BibTeX entry omits
`pages` rather than guess it, and it should be filled in from the publisher page directly before
final submission.

```bibtex
@article{abubakar2024hausa,
  author  = {Abubakar, Abdulqahar Mukhtar and Gupta, Deepa and Vekkot, Susmitha},
  title   = {Development of a diacritic-aware large vocabulary automatic speech recognition for Hausa language},
  journal = {International Journal of Speech Technology},
  year    = {2024}
}

@misc{adelani2022mafandmt,
  author       = {Adelani, David Ifeoluwa and Alabi, Jesujoba O. and Fan, Angela and Kreutzer, Julia and Shen, Xiaoyu and Reid, Machel and Ruiter, Dana and Klakow, Dietrich and Nabende, Peter and Chang, Ernie and others},
  title        = {A Few Thousand Translations Go a Long Way! Leveraging Pre-trained Models for African News Translation},
  howpublished = {arXiv:2205.02022},
  year         = {2022}
}

@article{ayoola2026automatic,
  author  = {Ayoola, Gbolahan and Olukanmi, Peter O.},
  title   = {Automatic Diacritization Models for a High-Population Low-Resource African Language (Yor{\`u}b{\'a})},
  journal = {Applied Sciences},
  volume  = {16},
  number  = {12},
  pages   = {6195},
  year    = {2026}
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
  year      = {2026}
}

@inproceedings{cotosolano2026diacritic,
  author    = {Coto-Solano, Rolando and others},
  title     = {Diacritic Restoration for Low-Resource Indigenous Languages: Case Study with Bribri and Cook Islands M{\=a}ori},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  address   = {Palma de Mallorca, Spain},
  year      = {2026}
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
  author  = {Jimoh, Toheeb Aduramomi and others},
  title   = {Bridging Gaps in Natural Language Processing for Yor{\`u}b{\'a}: A Systematic Review of a Decade of Progress and Prospects},
  journal = {Natural Language Processing Journal},
  year    = {2025}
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
  year      = {2020}
}

@article{ogheneruemu2023diacritic,
  author  = {Ogheneruemu, Kingsley and others},
  title   = {Diacritic Restoration for Yoruba Text with Under Dot and Diacritic Mark Based on LSTM},
  journal = {FUOYE Journal of Engineering and Technology},
  volume  = {8},
  number  = {3},
  year    = {2023}
}

@inproceedings{ojo2025afrobench,
  author    = {Ojo, Jessica and Ogundepo, Odunayo and Oladipo, Akintunde and Ogueji, Kelechi and Lin, Jimmy and Stenetorp, Pontus and Adelani, David Ifeoluwa},
  title     = {AfroBench: How Good are Large Language Models on African Languages?},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year      = {2025}
}

@misc{olawole2024yad,
  author       = {Olawole, Akindele Michael and others},
  title        = {YAD: Leveraging T5 for Improved Automatic Diacritization of Yor{\`u}b{\'a} Text},
  howpublished = {arXiv:2412.20218},
  year         = {2024}
}

@inproceedings{orife2018attentive,
  author    = {Orife, Iroro},
  title     = {Attentive Sequence-to-Sequence Learning for Diacritic Restoration of Yor{\`u}b{\'a} Language Text},
  booktitle = {Proceedings of Interspeech 2018},
  year      = {2018}
}

@misc{reasat2023unicode,
  author       = {Reasat, Tahsin and others},
  title        = {Unicode Normalization and Grapheme Parsing of Indic Languages},
  howpublished = {arXiv:2306.01743},
  year         = {2023}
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
  author  = {Siminyu, Kathleen and Abbott, Jade and T{\'u}b{\`o}s{\`u}n, K{\d{o}}l{\'a} and Anuoluwapo, Aremu and Sibanda, Blessing K. and Yeboah, Kofi and Adelani, David and Mokgesi-Selinga, Masabata and Apina, Frederick R. and Mthembu, Angela Thandizwe and Ramkilowan, Arshath and Oladimeji, Babatunde},
  title   = {Consultative engagement of stakeholders toward a roadmap for African language technologies},
  journal = {Patterns},
  year    = {2023}
}

@misc{stankevicius2022correcting,
  author       = {Stankevi{\v{c}}ius, Lukas and Lukoševi{\v{c}}ius, Mantas},
  title        = {Correcting Diacritics and Typos with a ByT5 Transformer Model},
  howpublished = {arXiv:2201.13242},
  year         = {2022}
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
every language in Table 2, fine-tuned independently per language. Optimizer, learning-rate
schedule, and warmup are Hugging Face `Seq2SeqTrainingArguments` defaults (`adamw_torch`, linear
decay, zero warmup steps, zero weight decay) — none of these were overridden for this paper's
results. Checkpoint evaluation and saving both run every epoch (`eval_strategy="epoch"`,
`save_strategy="epoch"`), with the single best checkpoint kept per run
(`load_best_model_at_end=True`, `save_total_limit=1`).

| Hyperparameter | Value |
|---|---|
| Base model | `google/byt5-small` |
| Max sequence length (input and target) | 512 |
| Epochs | 5 (10 for the Ewe extension result, Section 5.5) |
| Train / eval batch size | 8 / 8 |
| Learning rate | 5e-4 |
| Optimizer | AdamW (`adamw_torch`, HF default) |
| LR schedule | Linear decay, no warmup (HF default) |
| Weight decay | 0.0 (HF default) |
| Checkpoint selection metric | Evaluation-time CER (Section 4.4) |
| Mixed precision | `bf16` (A100) |
| Seeds | 42, 43, 44 |
| Hardware | 2x A100 80GB, single GPU per run (`CUDA_VISIBLE_DEVICES`) |
| `torch` / `transformers` / `accelerate` | 2.10.0+cu128 / 5.0.0 / 1.13.0 |

Wall-clock per seed varied by language with training-set size (Table 1): `bbj` averaged 15.7
minutes per seed, `ibo` 30.9, `fon` 36.3, `wol` 36.8, and `yor` 56.3 (mean of 3 seeds each,
`results/train_3seed.json`).

### Appendix B: Full metric results

Table 2 reports DER, CER, diacritic F1, and SVR. The remaining five of the nine metrics defined
in Section 4.3 are transcribed below in the same mean $\pm$ std, 3-seed form, from
`results/train_3seed.json`.

| Language | WER | WDER | BLEU | ChrF | Diacritic precision |
|---|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0553 $\pm$ 0.0009 | 0.0863 $\pm$ 0.0010 | 87.68 $\pm$ 0.21 | 94.88 $\pm$ 0.09 | 0.918 $\pm$ 0.003 |
| Wolof (`wol`) | 0.0425 $\pm$ 0.0004 | 0.0931 $\pm$ 0.0024 | 93.20 $\pm$ 0.07 | 97.21 $\pm$ 0.03 | 0.921 $\pm$ 0.002 |
| Yorùbá (`yor`) | 0.1402 $\pm$ 0.0014 | 0.1441 $\pm$ 0.0013 | 72.36 $\pm$ 0.21 | 86.23 $\pm$ 0.11 | 0.905 $\pm$ 0.001 |
| Fon (`fon`) | 0.3135 $\pm$ 0.0038 | 0.3384 $\pm$ 0.0053 | 44.38 $\pm$ 0.44 | 70.19 $\pm$ 0.20 | 0.698 $\pm$ 0.002 |
| Ghomálá' (`bbj`) | 0.6220 $\pm$ 0.0224 | 0.4202 $\pm$ 0.0020 | 32.29 $\pm$ 2.72 | 67.69 $\pm$ 1.43 | 0.586 $\pm$ 0.029 |

Diacritic recall is omitted, being exactly $1 - \text{DER}$ (Section 4.3) and already given by
Table 2's DER column.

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
