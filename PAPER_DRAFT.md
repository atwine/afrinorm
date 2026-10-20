# AfriNorm — paper draft

**Title:** AfriNorm: An Open, Extensible System for Diacritic Restoration in African Languages

## Authors and Affiliations

Mugume Twinamatsiko Atwine, Muwonge Lawrence, Kintu Timothy, Khalifan Muwonge, Ronald Galiwango,
Grace Kebirungi, Daudi Jjingo

[PLACEHOLDER — assign affiliation numbers 1 to 3 to each author]

$^{1}$ Africa Centers of Excellence in Bioinformatics and Data Intensive Sciences (ACE), Kampala, Uganda
$^{2}$ Infectious Diseases Institute, Kampala, Uganda
$^{3}$ School of Computer Science, Makerere University, Kampala, Uganda

Corresponding author: daudij@idi.co.ug

## Keywords

diacritic restoration, African languages, low-resource NLP, byte-level models, ByT5, multilingual
models, evaluation protocol, error analysis, AfriADR

## Abstract

Many African languages use tone marks and other diacritics to distinguish words that would
otherwise be spelled the same. Much digital text drops these marks, leaving words ambiguous.
Neural restoration systems have mostly been built one language at a time and scored in their own
way. What is missing is one reusable system that adds languages without rewriting its shared code
and scores every language the same way. We present AfriNorm, an open system built on the
byte-level model ByT5-small, whose shared training and scoring code new languages reuse
unchanged. We evaluated AfriNorm on the five AfriADR benchmark languages, with five training runs
per language and two baselines. Averaged over runs, the diacritic error rate ranged from 0.0602
for Igbo to 0.387 for Ghomálá', and every run ranked the languages in the same order. Over three
runs, one joint model for all five languages lowered the error rate in each, by 5.1% on average,
at no extra training cost. As scored, a large language model prompted without examples made more
errors on all five languages, partly because it changed letters in most sentences. In Fon and
Ghomálá', most word errors fell on words seen in training with more than one marked spelling.
Ewe was added without changing the shared code (error rate 0.645), but the Bambara and Twi texts
carried too few diacritics to evaluate. All test inputs were made by removing diacritics
automatically, so naturally written text remains untested. The code and trained models will be
released.

---

## 1. Introduction

Many African languages use diacritics, such as tone marks and dots under letters, to tell words
apart. In Yorùbá, "Sugbon sibesibe, Mama o gbagbo" and "Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́" are
different sentences to a reader and to a model (example from Ojo et al., 2025). In Hausa,
removing diacritics increases the number of words that share one spelling (Abubakar et al.,
2024). Yet much digital text in these languages is typed without the marks, because keyboards
make them hard to enter (Scannell, 2011). For Yorùbá, the marks are missing from almost all
electronic text, although they matter for speech and language processing (Orife, 2018). A review
of a decade of Yorùbá NLP names this dependence on diacritics as a significant obstacle (Jimoh et
al., 2025). The cost differs between tasks, however. Machine translation into English was largely
unaffected when the source diacritics were removed (Chen et al., 2024).

Adding the missing marks back automatically is called diacritic restoration. Early tools restored
marks for many African languages with a single method (De Pauw et al., 2007; Scannell, 2011).
Neural models followed. Byte-level models, which read text as raw bytes, matched earlier systems
while training on less data (Stankevičius et al., 2022). For Bribri and Cook Islands Māori,
fine-tuned character-level models performed best, likely because they read each letter as bytes
(Coto-Solano et al., 2026). In that study, reliable results began at about 10,000 words of
training text. A shared test set for five African languages, AfriADR, also exists (Ojo et al.,
2025).

Most neural restoration for African languages has, however, been built one language at a time.
Yorùbá alone has at least five separately published systems (Orife, 2018; Orife et al., 2020;
Ogheneruemu et al., 2023; Olawole et al., 2024; Gali and Muhammad, 2026). These systems were scored on different test
sets and with different definitions of the error rate, so most of their scores cannot be compared
directly. One study trained restoration for 36 African languages together with translation, but
we found no released implementation of it (Chen et al., 2024). What is missing for African
languages is one reusable system that can take new languages without rewriting its shared code
and score every language the same way.

This paper presents AfriNorm, a system built to address that gap. AfriNorm fine-tunes the
byte-level model ByT5-small to restore diacritics. New languages reuse its shared training and
scoring code unchanged. Each needs only a configuration file, a data loader for its corpus and a
run script. The same code trains either one model per language or one joint model for several
languages, and it scores every language with the same evaluation code.

The paper makes three contributions. The system contribution is AfriNorm itself, with trained
models that are to be released (Section 9.1). We added Ewe, Bambara and Twi from MAFAND-MT, the
news corpus behind AfriADR, without changing the shared training or evaluation code. Only the Ewe
texts carried enough marks to evaluate. Over three seeds, one joint model also reached a lower
mean error rate than five separate models on each of the five AfriADR languages. The evaluation
contribution is one protocol for every language. Each AfriADR language was trained five times,
each time with a different random seed, and scored on nine metrics. The system was compared with
a character tagger and a large language model under the same scoring code. The analysis
contribution examines why some languages are harder than others. It combines an error analysis
with the diacritic complexity measures of Cohen and Pinter (2026).

The rest of the paper follows this order. Section 2 reviews related work. Section 3 describes how
AfriNorm works, and Section 4 describes the data, training and evaluation. Section 5 reports the
results, and Section 6 relates them to diacritic complexity. Section 7 discusses the findings and
their limits, and Section 8 concludes. Section 9 covers reproducibility, data availability and
ethics.

---

## 2. Related Work

**Benchmarks.** AfriADR is part of AfroBench, a benchmark built to measure how large language
models perform on African languages (Ojo et al., 2025). It covers five languages: Ghomálá', Fon,
Igbo, Wolof and Yorùbá. It was built by removing the diacritics from sentences of MAFAND-MT, a
news translation corpus (Adelani et al., 2022; Ojo et al., 2025). AfriADR provides training,
validation and test splits, but no restoration tool. This paper uses AfriADR as its main
benchmark instead of proposing a new one. This choice follows the participatory approach of the Masakhane community (Nekoto et al.,
2020). It also answers calls for shared goals across African language technology projects
(Siminyu et al., 2023).

**Early tools for many languages.** The first restoration methods for African languages covered
many languages at once. De Pauw et al. (2007) predicted diacritics from the surrounding letters
and applied one method to seven African languages, including Yorùbá. Scannell (2011) turned a
variant of that method into an open-source package and trained models for more than 100
languages. His task was wider than ours, because it also restored modified letters such as ɛ
and ɔ. AfriNorm treats these as ordinary letters (Section 5.6). Rule-based systems have also been
built for single languages, such as Northern Sotho (Malema et al., 2022).

**Neural systems for single African languages.** Since then, most neural restoration for African
languages has advanced one language at a time. Yorùbá alone has a sequence-to-sequence model
(Orife, 2018) and its update, trained on a larger corpus and tested on news text (Orife et al.,
2020). It also has a syllable-based LSTM (Ogheneruemu et al., 2023), a T5 model with the YAD
benchmark (Olawole et al., 2024) and a ByT5 model (Gali and Muhammad, 2026). Gali and Muhammad
scored their model and five released Yorùbá models on YAD under one protocol, and released their
training code. That comparison covers one language. For Hausa, diacritics have been handled
inside speech recognition instead (Abubakar et al., 2024). The one study that we found covering
many African languages trained restoration together with translation (Chen et al., 2024). It
covered 36 African and 19 European languages, and we found no released implementation of it.

**Large language models.** Whether large language models restore diacritics better than trained
systems is still debated. Toyin et al. (2026) found that many off-the-shelf large language models
outperformed specialised systems for Arabic and Yorùbá, although the smaller models
hallucinated. Ayoola and Olukanmi (2026) found a fine-tuned Yorùbá model slightly ahead of
GPT-5.2 and Gemini 3.1 Pro. Section 5.4 adds a comparison across five African languages.

**Byte-level and language-independent models.** Evidence for byte-level models comes mostly from
outside Africa. Stankevičius et al. (2022) fine-tuned ByT5 on 12 languages plus Lithuanian.
Their model matched earlier systems with less training data, and it restored diacritics in words
unseen during training with over 76% accuracy. Náplava et al. (2018) released a
language-independent tool and built a dataset for twelve languages, none of them African.
Náplava et al. (2021) evaluated a BERT-based model on twelve languages and released its code.
Coto-Solano et al. (2026) found fine-tuned character-level models best for Bribri and Cook
Islands Māori, with reliable results from about 10,000 words of data. Malik et al. (2026)
applied ByT5-small to Kashmiri and released the model, data and code.

**Text encoding.** How text is prepared before training also affects diacritics. Gorman and
Pinter (2025) demonstrated that inconsistent encoding of accented characters, and the removal of
diacritics, harm NLP systems across languages and scripts. Janssen (2026) released flexiPipe, an
NLP pipeline for 33 African languages that includes Unicode normalisation, a step it describes as
often overlooked. flexiPipe does not restore diacritics. AfriNorm normalises all text before
training (Section 3.2).

**Why some languages are harder.** Two studies measured how strongly a writing system depends on
its diacritics. Chen et al. (2024) proposed six such measures and found that languages with
higher values had higher restoration error. Cohen and Pinter (2026) proposed related measures
for 15 languages and found the same pattern. For scripts that combine several marks, their
structural measure had the strongest association with restoration accuracy. Section 6 applies
the measures of Cohen and Pinter to the five AfriADR languages.

**The gap.** These strands leave one combination unaddressed. The early tools covered many
African languages but predate neural models. Most neural systems target one language, and the
one multilingual study released no implementation that we could find. The language-independent
neural tools were not evaluated on African languages. To our knowledge, no existing system lets
new African languages reuse one neural restoration code base unchanged and scores every language
under one protocol. AfriNorm provides that combination, although none of its parts is new on its
own.

---

## 3. System Design

AfriNorm takes a sentence written without diacritics and returns the same sentence with its
diacritics restored. Figure 1 outlines its six steps. Only step 1, adding a language, is written
separately for each language. Steps 2 to 5 are shared code that every language uses unchanged.
Step 6 is the release of the trained models, which has not yet taken place (Section 9.1). This
section describes steps 1 to 5 in turn.

![Figure 1](paper_figures/figure1_workflow.png)
**Figure 1: How AfriNorm works. Step 1 is the only one written for each language or corpus: a configuration file, a data loader and a run script. Steps 2 to 5 are shared code that every language reuses unchanged. The close-ups show each step on real files and data: the Ghomálá' configuration, the Unicode form of ọ́, a sentence as bytes, the two ways to train, the letter-by-letter skeleton projection of a Yorùbá word, and the reported metrics. Model weights are not yet public (Section 9.1). Generated by `scripts/make_paper_figures.py` (`paper_figures/figure1_workflow.pdf`).**

### 3.1 Adding a language

Each language is described in a short configuration file. Figure 2 reproduces the file for Ghomálá'
(`bbj`) and explains each field. The file names the language and its script, lists the
diacritic marks the language uses, names the source corpus and lists the metrics to report.
AfriNorm validates each file when it loads it and rejects a file with a missing or malformed
field. In this version, however, the run scripts do not yet read these files. Each run script
chooses its data loader and settings directly (Section 7.2).

![Figure 2](paper_figures/figure2_config.png)
**Figure 2: The configuration file for Ghomálá' (`configs/languages/bbj.yaml`), with each field explained. The tiles show the 10 diacritic marks the file declares, each on the letter o. Generated from the file itself by `scripts/make_paper_figures.py` (`paper_figures/figure2_config.pdf`).**

Each language also needs a data loader. A loader reads one corpus and returns pairs of
sentences. The first sentence of each pair has no diacritics and is the model's input. The
second is the original sentence, which the model learns to produce. The loaders for the two
corpora used here, AfriADR and MAFAND-MT, are called in the same way: `load_split(language,
split)`, where the split is the training, validation or test portion (Section 4.1). The shared
training and scoring code therefore never needs to know which language or corpus it is working
with.

AfriADR already provides such pairs. MAFAND-MT provides only the original sentences, so its
loader removes the diacritics itself, using the same rules as the scoring code. Adding Ewe,
Bambara and Twi from MAFAND-MT took three new parts: this loader (61 lines of code, not counting
blank lines and comments), three
configuration files and one run script that sets each language's training options. None of the
shared code described in Sections 3.2 to 3.5 changed (Section 5.6).

### 3.2 Preparing the text

All text is converted to one Unicode form, called NFC, before training. Unicode, the standard
that computers use to store text, can store an accented letter in two ways. It can be one
combined character, or a plain letter followed by a separate mark. The two forms look identical
on screen but are stored as different bytes, so a model would learn them as two different
targets. Ansary et al. (2024) report that such inconsistent storage produces malformed words in
Indic scripts. The same problem occurred here: most Ghomálá' training sentences in AfriADR store
their marks in the separated form. Converting them changed the Ghomálá' diacritic error rate
(DER, Section 4.4) only slightly, from 0.391 to 0.386 in a single run (Appendix D). We keep the
step because it makes the training targets consistent.

### 3.3 The model

The model is ByT5-small (Xue et al., 2022), a neural network with 300 million parameters that
its authors pretrained on multilingual web text. It reads a whole input sentence and writes a
new output sentence. It treats text as raw bytes, the units in which computers store
characters. Working on bytes has two advantages here. Any script and any diacritic mark can be
written as bytes, so a new language never needs a new vocabulary. Models that work on bytes or
characters also suit small datasets: in a study of two languages with little training data,
Coto-Solano et al. (2026) found fine-tuned character-level models the most accurate.

The same code trains the model in two ways. It can train one model per language, or one joint
model on several languages at once. The joint model receives a short language tag at the start
of each input (Section 4.3). The code can also use the larger ByT5-base model, with 580 million
parameters, in place of ByT5-small.

### 3.4 Restoring diacritics

The trained model writes out the whole sentence, letters and marks together. A model that
rewrites whole sentences can also change letters it should leave alone. AfriNorm therefore
applies a fixed rule after the model: it keeps the letters of the input and takes only the
diacritic marks from the model's output. We call this rule skeleton projection, where the
skeleton is the sequence of letters without their marks. After projection, the model can add,
remove or change a mark, but it cannot change a letter. Malik et al. (2026) use the same rule,
under the same name, in their system for Kashmiri.

### 3.5 Scoring

The scoring code is a separate module, so other projects can use it without AfriNorm's model.
It compares each output sentence with its reference, the correct original sentence, and
computes nine metrics from that single comparison. Section 4.4 describes the metrics and one
known limitation.

---

## 4. Experimental Setup

### 4.1 Data

The main benchmark is AfriADR (Ojo et al., 2025). For five languages, it pairs each sentence
without diacritics with the same sentence as originally written, with its diacritics. Each
language is divided into three fixed parts, called splits. The model learns from the training
split. The validation split is used during training to choose between versions of the model.
The test split is kept out of training and model choice, and is used to report scores. Table 1
lists the size of each split. The training splits range from 2,232 sentences for Ghomálá' to
6,998 for Igbo.

**Table 1: AfriADR split sizes, in sentences. Generated by `scripts/make_paper_tables.py` (`paper_tables/table1_data.md`).**

| Language | Train | Validation | Test |
|---|---:|---:|---:|
| Igbo (`ibo`) | 6,998 | 1,500 | 1,500 |
| Yorùbá (`yor`) | 6,644 | 1,544 | 1,558 |
| Wolof (`wol`) | 3,360 | 1,506 | 1,500 |
| Fon (`fon`) | 2,637 | 1,227 | 1,579 |
| Ghomálá' (`bbj`) | 2,232 | 1,133 | 1,430 |

To test how easily a new language can be added, we used three further languages from MAFAND-MT
(Adelani et al., 2022), the news translation corpus from which AfriADR was built: Ewe, Bambara
and Twi. For these languages, the AfriNorm loader removed the diacritics itself (Section 3.1).

### 4.2 Training

Each AfriADR language was trained separately, starting from the published ByT5-small model.
Training ran for 5 epochs, where one epoch is one pass through all the training sentences. The
model was updated after every batch of 8 sentences, with a learning rate of 5e-4, the setting
that controls the size of each update. To save memory and time, training used mixed precision
(`bf16`), which stores most numbers with fewer bits. All other settings were the defaults of the
Hugging Face Transformers library (Wolf et al., 2020), and Appendix A lists them.

Training involves random choices, such as the order in which the sentences are presented. A
seed is a number that determines these choices. We trained every language with five seeds (42 to 46)
and report the mean and the sample standard deviation across the five runs. The spread across
seeds indicates how much a result depends on chance. Three smaller experiments used three seeds
(42 to 44): the joint model, ByT5-base and Ewe.

Training saved a copy of the model, called a checkpoint, after each epoch. We kept the
checkpoint with the lowest character error rate (CER) on the validation split. CER counts the
characters that must be added, removed or replaced to turn the output into the reference, as a
share of the reference's length. We did not use the validation loss, the quantity that training
itself minimises, for this choice. Most bytes are plain letters that the model almost always
predicts correctly, so the loss can keep falling while the diacritics stop improving. The CER
for this choice was computed on the model's raw output, before skeleton projection.

Ewe was trained for 10 epochs instead of 5. About half of the Ewe training sentences carry no
diacritic, so in 5 epochs the model would see fewer marked sentences than it sees for
Ghomálá', the smallest AfriADR language. We set the Ewe budget before training and did not tune
it. The target was the number of marked sentences that Ghomálá' training passes through in 5
epochs: 2,232 sentences, nearly all of them marked, five times over, or 11,160. To estimate the
share of marked Ewe sentences, we used the Ewe test split, where it is 63%. This estimate called
for 8.7 epochs, which we rounded up to 10. The training split later proved to have a lower
share, 51%, so Ewe received 10,350 marked sentence passes, about 93% of the Ghomálá' figure.

To test whether a larger model is more accurate, we also trained ByT5-base on Yorùbá with the same settings
and seeds 42 to 44.

To produce its output, the model writes a sentence one byte at a time and always picks the most
likely next byte, a method called greedy decoding. We switched off a common generation setting,
`no_repeat_ngram_size=3`, which forbids the model to repeat any sequence of three bytes. Text
stored as bytes repeats such sequences constantly. Between 89% and 98% of the AfriADR test
references contain a repeated three-byte sequence, so with the setting on, the model could not
produce them exactly. In earlier single runs for Wolof, Yorùbá and Fon, switching the setting
off lowered DER by 55% to 82%.

The model reads and writes at most 511 bytes of text per sentence, plus one end marker. Longer
sentences were cut at that point, both in training and in the output. Few test sentences are
this long: 32 in Fon (2.0%), 18 in Yorùbá and 11 in Wolof, and none in Igbo or Ghomálá'. In
these sentences, the letters beyond the cut keep no marks, and those missing marks count as
errors.

### 4.3 The joint model

The joint model is one ByT5-small model trained on all five AfriADR languages at once. It tests
whether one model can serve all five languages as well as five separate models. Each input
starts with a short language tag, such as `<yor> `, so that the model can tell the languages
apart. The target has no tag. The five training splits were pooled as they are, without adding
or removing sentences, and the model was trained for 5 epochs. The joint model therefore saw
the same sentences as the five separate models together, and made almost the same number of
updates.

To choose the checkpoint, we computed validation CER for each language separately and took the
plain average. In this way, the languages with more sentences do not decide the checkpoint for
the others. At test time, each language was scored on its own, after skeleton projection onto
the input without its tag. The tag adds 6 bytes to each input, which pushed two more Fon
sentences over the length limit, one in training and one in validation. No test sentence was
affected.

### 4.4 Metrics

We report nine metrics, all computed from one alignment between each output and its reference.
DER is the main metric. It is the share of letters that carry a mark in the reference but whose
marks the output omits or restores wrongly. A DER of 0.10 therefore means that one marked letter
in ten is wrong. Diacritic recall, the share of marked letters restored correctly, equals
1 − DER. DER does not penalise marks added where none belong, so we also report diacritic
precision, the share of the output's marked letters whose marks are correct, and diacritic F1,
which combines precision and recall. The word-level diacritic error rate (WDER) is the share of
words that carry a mark in the reference but whose marks the output does not match exactly. CER
and the word error rate (WER) count all differences from the reference, in characters and in
words. BLEU (Papineni et al., 2002) and ChrF (Popović, 2015) are two standard scores from
machine translation that measure how much of the reference's word and character sequences the
output reproduces. Published studies define DER in different ways (Section 5.5), which is
another reason to report all nine metrics.

The scoring code has one known limitation. It aligns the output with the reference by their
letters without marks, and then compares the marks letter by letter. If the output changes a
letter, the alignment breaks, and every mark in the affected stretch counts as wrong, even marks
that the output restored correctly. To make this visible, we report the skeleton violation rate
(SVR) with every score. SVR is the share of sentences in which the output's letters, ignoring
marks, differ from the reference's. For a system that rewrites letters freely, SVR is high and
its DER overstates its errors, so that DER is an upper bound. AfriNorm keeps the input's letters,
so its SVR can be above zero only where the input's letters already differ from the
reference's. This happens in 1.8% of the Wolof test sentences, in 0.3% of the Yorùbá ones and in
none for the other three languages.

### 4.5 Baselines and calibration

We compared AfriNorm with two other approaches, scored by the same code. The first is a
BiLSTM-CRF (Huang et al., 2015), a smaller and older type of neural network that labels each
character with the diacritic it should carry. We trained it from scratch for 8 epochs on a
laptop processor, with seeds 42 to 44, for all five languages. The second is a large language
model, Llama 3.3 70B Instruct (Grattafiori et al., 2024), which we used without any training for
this task. We ran a version compressed to 4-bit numbers to reduce its memory use
(`Meta-Llama-3.3-70B-Instruct-AWQ-INT4`) on a local server. It received one sentence per
request, with a fixed prompt that named the language and asked for the restored sentence only,
without examples (Appendix C). We did not set its sampling options, so the server's defaults
applied, and we ran it once.

To compare our scoring code with a published evaluation, we also scored an existing Yorùbá model
that we did not train. The model, `Davlan/mT5_base_yoruba_adr`, is one of the four models that
Ayoola and Olukanmi (2026) evaluated. We ran it on the same test file of the YAD corpus (Olawole
et al., 2024) that they used, 3,330 sentences with all diacritics removed, and compared our
scores with theirs.

---

## 5. Results

### 5.1 Five AfriADR languages

Table 2 reports the main result. DER ranged from 0.0602 for Igbo to 0.387 for Ghomálá'. In other
words, the model restored about 94 of every 100 marked letters correctly in Igbo, and about 61 in
Ghomálá'. Every seed ranked the languages in the same order: Igbo, Wolof, Yorùbá, Fon and
Ghomálá'.

Figure 3 plots each language's DER against the size of its training set. The two smallest
training sets, Fon (2,637 sentences) and Ghomálá' (2,232), had the highest error rates. Size did
not set the whole order, however. Wolof, with about half as much training data as Igbo, scored
better than Yorùbá. Igbo and Yorùbá have training sets of similar size (6,998 and 6,644
sentences), yet Yorùbá's DER was 1.6 times Igbo's.

**Table 2: Per-language ByT5-small, mean $\pm$ sample standard deviation over five seeds (42 to 46), best to worst DER. SVR = skeleton violation rate (Section 4.4), identical across seeds. Generated by `scripts/make_paper_tables.py` (`paper_tables/table2_main.md`).**

| Language | DER | CER | Diacritic F1 | SVR |
|---|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0602 $\pm$ 0.0030 | 0.0139 $\pm$ 0.0002 | 0.929 $\pm$ 0.001 | 0.000 |
| Wolof (`wol`) | 0.0866 $\pm$ 0.0029 | 0.0084 $\pm$ 0.0001 | 0.917 $\pm$ 0.001 | 0.018 |
| Yorùbá (`yor`) | 0.0946 $\pm$ 0.0014 | 0.0480 $\pm$ 0.0004 | 0.905 $\pm$ 0.001 | 0.003 |
| Fon (`fon`) | 0.330 $\pm$ 0.003 | 0.0845 $\pm$ 0.0006 | 0.684 $\pm$ 0.002 | 0.000 |
| Ghomálá' (`bbj`) | 0.387 $\pm$ 0.008 | 0.130 $\pm$ 0.005 | 0.604 $\pm$ 0.014 | 0.000 |

![Figure 3](paper_figures/figure3_der_vs_size.png)
**Figure 3: DER per language against the number of training sentences, ByT5-small, seeds 42 to 46. Large dots are means over the five seeds and small dots are single seeds, mostly hidden behind the means because the seeds agree closely. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure3_der_vs_size.pdf`).**

The results varied little between seeds. The largest standard deviation, 0.008 for Ghomálá', is
about 40 times smaller than the gap of 0.327 between Igbo and Ghomálá'. Wolof and Yorùbá were the
closest pair, and even their seeds did not overlap: Wolof scored between 0.082 and 0.090, and
Yorùbá between 0.093 and 0.096. Appendix B reports the other metrics.

Earlier single runs had placed Wolof behind Yorùbá, at 0.150 against 0.096. Those runs used
different settings. Among other differences, Wolof sentences were cut at half the length used
later, and checkpoints were chosen by validation loss instead of CER. The change in Wolof's DER is
more than 20 times its spread across seeds, so the earlier order reflected those settings, not
chance.

Two features of the AfriADR data affect the smaller columns of Table 2, but not DER. The first
concerns SVR, which is above zero for Wolof and Yorùbá because of the data, not the model. In 27
Wolof test sentences (1.8%), the input's letters differ from the reference's before any model
runs. Most of these inputs write an ellipsis as three full stops, where the reference uses a
single ellipsis character. Yorùbá has four such sentences. The rate was identical in every seed
and for the BiLSTM-CRF baseline.

The second feature affects CER. The Ghomálá' references contain 3,999 no-break spaces, a special
space character (U+00A0), where the inputs have ordinary spaces. Wolof has 233 and Fon has 3. CER
counts each of these as an error. When all spaces were treated alike, Ghomálá' CER fell from
0.128 to 0.087, and Wolof CER from 0.0084 to 0.0073 (seeds 45 and 46; Appendix E). DER, WDER and
diacritic F1 ignore spaces and are not affected.

### 5.2 One model for all five languages

This experiment asked whether one joint model can match five separate models (Section 4.3). We
compared the joint model with the separate models trained with the same three seeds, 42 to 44.
Table 3 and Figure 4 report the result.

**Table 3: One joint model against five separate models, ByT5-small, seeds 42 to 44. DER is the mean $\pm$ sample standard deviation over the three seeds; CER and F1 are means. Generated by `scripts/make_paper_tables.py` (`paper_tables/table_joint.md`).**

| Language | DER, separate (seeds 42-44) | DER, joint (seeds 42-44) | Change | CER separate / joint | F1 separate / joint |
|---|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0596 $\pm$ 0.0015 | 0.0572 $\pm$ 0.0019 | -4.1% | 0.0139 / 0.0138 | 0.929 / 0.930 |
| Wolof (`wol`) | 0.0852 $\pm$ 0.0029 | 0.0729 $\pm$ 0.0012 | -14.4% | 0.0084 / 0.0075 | 0.918 / 0.929 |
| Yorùbá (`yor`) | 0.0938 $\pm$ 0.0010 | 0.0926 $\pm$ 0.0013 | -1.3% | 0.0478 / 0.0468 | 0.906 / 0.908 |
| Fon (`fon`) | 0.330 $\pm$ 0.004 | 0.319 $\pm$ 0.002 | -3.4% | 0.0844 / 0.0829 | 0.684 / 0.693 |
| Ghomálá' (`bbj`) | 0.389 $\pm$ 0.003 | 0.379 $\pm$ 0.005 | -2.6% | 0.132 / 0.124 | 0.598 / 0.624 |

Joint DER lower in 14 of 15 language-seed pairs (mean relative change -5.1%). Exact sign-flip p over the pairs: 0.0001; with the seed as the unit (n=3): 0.25.

The joint model had a lower DER than the separate models for every language. The gain was
largest for Wolof (14.4%) and smallest for Yorùbá (1.3%). Fon and Ghomálá', the two smallest
training sets, gained 3.4% and 2.6%. Across the 15 pairs of language and seed, the joint model
was lower in 14, by 5.1% on average. In the one exception, Yorùbá with seed 42, the two models
differed by 0.1%. CER and diacritic F1 moved in the same direction, and the ranking of the
languages did not change.

![Figure 4](paper_figures/figure4_joint_vs_separate.png)
**Figure 4: Change in DER when one joint model replaces five separate models, seeds 42 to 44. Left: mean change per language over the three seeds. Right: mean change per seed over the five languages. Negative values favour the joint model. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure4_joint_vs_separate.pdf`).**

We also asked how likely so consistent a gain would be if the two approaches were in fact equally
good. An exact sign-flip test answers this question. It counts how often a gain at least this
large would appear if the sign of each difference were decided by a coin toss. Treating the 15 pairs as independent yields a probability (p) of 0.0001. The pairs are not fully independent,
however, because the five languages of one seed share one joint model. Counting each seed once,
all three seeds favoured the joint model, by 5.5%, 5.7% and 4.2%. With only three seeds, the smallest p this test can reach is 0.25. The gain is therefore consistent in direction and modest
in size, but three seeds cannot establish it statistically.

The joint model cost no more to train. One joint run took 169 to 173 minutes on one A100 GPU. The
five separate models together took 175 to 177 minutes per seed on the same type of GPU. The joint
model never copied its language tag into the output, in any of its 22,701 test outputs across
the three seeds.

### 5.3 A larger model

This experiment asked whether a larger model lowers the error rate. On Yorùbá, ByT5-base reduced
DER from 0.0946 to 0.0890, a reduction of 6% (Table 4). Every ByT5-base seed scored below every
ByT5-small seed. This reduction was larger than the joint model's on Yorùbá, whose DER was
0.0926. The larger model also cost more: each ByT5-base run took 77 minutes, against about 56
minutes for ByT5-small. It did not change the ranking, because Yorùbá at 0.0890 still trailed
Wolof with ByT5-small at 0.0866.

**Table 4: ByT5-base against ByT5-small on Yorùbá, mean $\pm$ sample standard deviation over seeds. Generated by `scripts/make_paper_tables.py` (`paper_tables/table_byt5_base.md`).**

| Yorùbá (`yor`) | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| ByT5-small (5 seeds) | 0.0946 $\pm$ 0.0014 | 0.0480 $\pm$ 0.0004 | 0.905 $\pm$ 0.001 |
| ByT5-base (3 seeds) | 0.0890 $\pm$ 0.0008 | 0.0453 $\pm$ 0.0005 | 0.912 $\pm$ 0.001 |

### 5.4 Comparison with other approaches

Table 5 and Figure 5 compare AfriNorm with the two other approaches of Section 4.5.

**Table 5: DER by approach, mean $\pm$ sample standard deviation over seeds where a model was trained. SVR = skeleton violation rate (Section 4.4). Generated by `scripts/make_paper_tables.py` (`paper_tables/table3_baselines.md`).**

| Language | ByT5, per language (5 seeds) | ByT5, joint (3 seeds) | BiLSTM-CRF (3 seeds) | Zero-shot Llama 3.3 70B (4-bit) | LLM SVR | LLM diacritic precision |
|---|---:|---:|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0602 $\pm$ 0.0030 | 0.0572 $\pm$ 0.0019 | 0.0789 $\pm$ 0.0224 | 0.543 | 0.61 | 0.14 |
| Wolof (`wol`) | 0.0866 $\pm$ 0.0029 | 0.0729 $\pm$ 0.0012 | 0.124 $\pm$ 0.006 | 0.843 | 0.57 | 0.18 |
| Yorùbá (`yor`) | 0.0946 $\pm$ 0.0014 | 0.0926 $\pm$ 0.0013 | 0.148 $\pm$ 0.006 | 0.389 | 0.83 | 0.61 |
| Fon (`fon`) | 0.330 $\pm$ 0.003 | 0.319 $\pm$ 0.002 | 0.305 $\pm$ 0.003 | 0.749 | 0.82 | 0.21 |
| Ghomálá' (`bbj`) | 0.387 $\pm$ 0.008 | 0.379 $\pm$ 0.005 | 0.422 $\pm$ 0.052 | 0.885 | 0.64 | 0.07 |

![Figure 5](paper_figures/figure5_baselines.png)
**Figure 5: DER by approach and language. Bars are means over the seeds where a model was trained, and black lines show the range across seeds. The large language model's bars are hatched because its DER is an upper bound (Section 4.4). The joint model's means cover three seeds and the per-language means five, as in Table 5. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure5_baselines.pdf`).**

As scored, the large language model was far behind ByT5 on every language. Its DER ranged from
0.389 to 0.885, against 0.057 to 0.387 for the two ByT5 systems, and was 2.3 to 9.7 times that of
the per-language ByT5 models. Part of this gap reflects a second failure. Although its prompt
asked it to leave the letters unchanged, the model changed letters in 57% to 83% of sentences.
In those sentences, the scoring code can count marks as wrong even when they are right (Section
4.4). Its DER is therefore an upper bound. Its diacritic precision (0.07 to 0.61) uses the same
alignment, so it is a lower bound. We did not keep the model's individual outputs, so we cannot
measure how much of the gap remains once the changed letters are set aside. The scores do
establish that, as a restoration system that must leave the letters intact, it failed on most
sentences in every language. Yorùbá was its best language, with a DER of 0.389 and a precision
of 0.61.

The BiLSTM-CRF was weaker than ByT5 on four languages but stronger on Fon. On Fon, it scored
0.305, against 0.330 for the separate ByT5 models and 0.319 for the joint model, and it was ahead
in every seed. Its results also varied more between seeds. On Ghomálá', its seeds ranged from
0.362 to 0.456. Its best seed beat every ByT5 seed, but its mean (0.422) did not, so a single run
would have reversed the comparison. We did not establish why the BiLSTM-CRF does better on Fon.

### 5.5 Agreement with a published evaluation

This comparison asked whether our scoring code reproduces the numbers of a published study for
the same model and test set (Section 4.5). Table 6 compares our scores with those reported by
Ayoola and Olukanmi (2026).

**Table 6: Our scores for `mT5_base_yoruba_adr` against those published by Ayoola & Olukanmi (2026, their Table 4), with text compared in composed (NFC) and decomposed (NFD) Unicode form. Generated by `scripts/make_paper_tables.py` (`paper_tables/table4_calibration.md`).**

| Metric | This harness (NFC) | This harness (NFD) | Published | Within 10%? |
|---|---:|---:|---:|---:|
| WER | 0.200 | 0.200 | 0.183 | Yes |
| WDER | 0.186 | — | 0.183 | Yes |
| BLEU | 66.5 | — | 68.7 | Yes |
| ChrF | 81.2 | — | 84.4 | Yes |
| CER | 0.111 | 0.096 | 0.349 | No |
| DER | 0.142 | 0.142 | 0.434 | No |

The word-level and sentence-level metrics agreed. WER, WDER, BLEU and ChrF were all within 10% of
the published values. This agreement indicates that our code reads the same test file and
matches the same words as the original study. The two character-level metrics did not agree:
our CER and DER were about one third of the published values.

For DER, a gap of this kind is not surprising, because studies define DER differently, for
example in what counts as a marked position and how changed letters are handled. CER has a
standard definition, so its gap is harder to explain. We tested one explanation, that the
published CER counted each mark as a separate character. Scoring with the marks separated (NFD
form) lowered our CER from 0.111 to 0.096, which moved it further from the published 0.349. This
explanation is therefore ruled out, and the cause of the gap remains unknown.

Our alignment cannot explain the lower DER either. The model changed letters in 45% of
sentences, and changed letters can only raise our DER (Section 4.4), not lower it. Our
word-level scores can therefore be compared with this published study, and our character-level
scores cannot.

### 5.6 Adding new languages

We added Ewe, Bambara and Twi from MAFAND-MT without changing the shared training or scoring
code. The new parts were a loader, three configuration files and a run script (Section 3.1).
This experiment asked whether the system then learns to restore marks in each new language.

**Ewe.** Over three seeds, AfriNorm lowered Ewe DER from 1.0, the score of the unchanged input,
to 0.645 (Table 7). In other words, it restored about a third of the marks that the input lacked.
The seeds ranged from 0.576 to 0.724, with a standard deviation of 0.075. That spread is about
ten times the largest spread among the AfriADR languages, so a single Ewe run would be a weak
basis for comparison. CER fell only from 0.0111 to 0.0098, because many Ewe sentences carry no
mark at all (Table 8).

**Table 7: Ewe, ByT5-small, 10 epochs with checkpoints chosen by CER (top), and the effect of the two changes from the first Ewe run, at seed 42 (bottom). Generated by `scripts/make_paper_tables.py` (`paper_tables/table_ewe.md`).**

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

Our first Ewe run used 5 epochs and chose checkpoints by validation loss. The final setting
changed both. The lower part of Table 7 separates the two changes at seed 42. Choosing
checkpoints by CER lowered DER from 0.870 to 0.761, and training for 10 epochs lowered it
further, to 0.634. Each change therefore accounts for about half of the gain.

**Bambara and Twi.** Neither language could be evaluated, and the data explain why (Table 8). Our
scoring counts a diacritic only where a mark is attached to a letter. Letters such as ɛ, ɔ, ɲ and
ŋ are letters in their own right, so they are neither removed nor scored. By this rule, the
Bambara test set contains no marked letters, and its training set contains five in 3,013
sentences. With nothing to score, DER is undefined, and the code reports 0.0 before and after
training. Twi is nearly as sparse. Its test set contains a single marked letter, so its DER of
1.0 before and after training records one missed mark.

**Table 8: Diacritic coverage of the MAFAND-MT splits, counted with the same rule that DER uses. For comparison, 94.9% (Igbo) to 99.8% (Ghomálá') of AfriADR training sentences carry a mark (`results/afriadr_diacritic_coverage.json`, from `scripts/afriadr_diacritic_coverage.py`). Generated by `scripts/make_paper_tables.py` (`paper_tables/table_coverage.md`, from `results/mafand_diacritic_coverage.json`).**

| Language (MAFAND-MT) | Train sentences | Train: share with a mark | Train: marked letters | Test sentences | Test: share with a mark |
|---|---:|---:|---:|---:|---:|
| Ewe (`ewe`) | 2,026 | 51.1% | 1,555 | 1,563 | 62.8% |
| Bambara (`bam`) | 3,013 | 0.2% | 5 | 1,500 | 0.0% |
| Twi (`twi`) | 3,337 | 3.1% | 118 | 1,500 | 0.1% |

A corpus in a language that uses diacritics may therefore contain almost none of them. AfriNorm
includes a script that measures this before training (`scripts/mafand_diacritic_coverage.py`).

### 5.7 Where the errors fall

To locate the remaining errors, we sorted every test word into three groups by how
it appeared in the training data, without its marks. A word was either unseen in training, seen
with one spelling, or seen with several spellings that differ only in their diacritics. Figure 6
and Appendix F report the result for seeds 45 and 46.

In Fon and Ghomálá', most words belong to the third group. In these two languages, 72% and 71%
of test words had several spellings in training, and these words carried 75% and 67% of all word
errors. In the other three languages, this group was either smaller (16% of Wolof words) or
easier: its error rate was 6.6% for Igbo and 11.0% for Yorùbá, against 32.6% for Fon and 35.1%
for Ghomálá'.

The model restored these words well when the correct spelling was also the most common one in
training: 88% to 99% of them were correct across the five languages. It struggled when the
sentence needed a less common spelling. Then only 20.9% of the Fon words and 20.4% of the
Ghomálá' words were correct, against 54.2% for Yorùbá. Such cases were also more frequent in the
two hardest languages, at 36% of the several-spelling words in Fon and 34% in Ghomálá', against
8% in Igbo and Wolof and 19% in Yorùbá. When the model was wrong, it chose the most common
spelling in 63% to 84% of cases.

![Figure 6](paper_figures/figure6_error_analysis.png)
**Figure 6: Where word errors fall, means of seeds 45 and 46. Each panel is one language, and each bar is one group of test words, sorted by how the word appeared in training. Bar width is the group's share of test words and bar height is its error rate, so bar area is proportional to its share of all word errors. The number above the violet bar is the error rate of several-spelling words. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure6_error_analysis.pdf`).**

In Fon and Ghomálá', nearly all of the wrong marks were tone marks. In seed 45, over 99% of
the marks that the model left out or added in these two languages were tone marks. The most frequent substitutions in
Ghomálá' replaced a circumflex with an acute accent (1,417 letters) and a caron with an acute
accent (559). In Fon, grave and acute accents were confused in both directions (2,105 and 1,396
letters). In both languages, the most frequent errors were therefore choices between two tone
marks on the same letter.

---

## 6. Diacritic Complexity and Difficulty

Section 5 found large differences between the languages, and Section 5.7 traced the hardest cases
to tone marks. This section asks whether a measure of how complex a language's diacritics are can
account for the ranking. We used the four measures proposed by Cohen and Pinter (2026), all
computed from correctly marked text. Rune surprisal (RS) measures how hard it is to guess the
marked form of a letter from the plain letter. It is low when one form dominates and high when
several forms are about equally common. Diacritic token surprisal (DTS) measures the same
uncertainty but treats each mark separately, so a letter that carries two marks counts twice.
Diacritic structural surprisal (DSS) reflects how many different marked forms a letter can take,
regardless of how often each one occurs. RS, DTS and DSS are measured in bits, the standard unit
of uncertainty. Density is the average number of marks per letter.

We computed the measures over all the correctly marked AfriADR text, from the training,
validation and test splits, because they describe the writing system rather than a model. Two
caveats apply. We computed the measures after the results were known, so this analysis tests
whether they are consistent with the ranking; it does not predict the ranking. Cohen and Pinter
also define the measures for each letter, and combining them into one number per language was
our own choice: a frequency-weighted average for RS and DTS, and a plain average over the
distinct forms for DSS. We made this choice without access to their code, so our values cannot
be compared directly with theirs. Table 9 and Figure 7 report the measures against DER.

**Table 9: Complexity measures against final DER (mean of five seeds), with the Spearman rank correlation and the exact two-sided permutation p over the five languages. Generated by `scripts/make_paper_tables.py` (`paper_tables/table5_complexity.md`).**

| Language | DER (5 seeds) | RS | DTS | DSS | Density |
|---|---:|---:|---:|---:|---:|
| `ibo` | 0.0602 | 0.259 | 0.007 | 2.105 | 0.120 |
| `wol` | 0.0866 | 0.255 | 0.029 | 1.742 | 0.059 |
| `yor` | 0.0946 | 1.086 | 0.572 | 2.254 | 0.454 |
| `fon` | 0.330 | 0.772 | 0.326 | 2.506 | 0.265 |
| `bbj` | 0.387 | 0.743 | 0.334 | 2.340 | 0.229 |
| Spearman ρ vs DER |  | +0.5 | +0.7 | +0.8 | +0.5 |
| Exact p (two-sided) |  | 0.450 | 0.233 | 0.133 | 0.450 |

DSS had the strongest association with DER, with a Spearman rank correlation (ρ) of 0.8. It was
followed by DTS (ρ = 0.7), and by RS and density (ρ = 0.5 each). Spearman's ρ measures how closely
two rankings agree, from −1 for opposite orders to 1 for the same order. With only five
languages, none of these correlations is statistically significant: the exact two-sided p-values
are 0.13 for DSS, 0.23 for DTS and 0.45 for RS and density. The order of the four measures
nevertheless matches the finding of Cohen and Pinter that, for scripts with several marks,
structural complexity has the strongest association with restoration accuracy. With five
languages, each correlation also depends heavily on single values. With the earlier single-run
DERs, in which Wolof and Yorùbá were in the opposite order (Section 5.1), the correlations were
0.6 for DSS, 0.4 for DTS and 0.1 for RS and density.

![Figure 7](paper_figures/figure7_complexity.png)
**Figure 7: The four complexity measures against five-seed DER for the five AfriADR languages, with Spearman ρ and the exact two-sided p. The large panel shows DSS, the measure with the strongest association. The small panels show DTS, RS and density, with each language in the same colour as in the large panel. No line is fitted, because no correlation is significant. Generated by `scripts/make_paper_figures.py` (`paper_figures/figure7_complexity.pdf`).**

The two ends of the ranking are consistent with a simple explanation. Fon and Ghomálá' have the
two highest DSS values and the two smallest training sets (Table 1). Their letters can take many
marked forms, and there is little data from which to learn which form a sentence needs. Section
5.7 found this pattern in their errors. Igbo, at the other end, has by far the lowest DTS
(0.007), which means that its marks are almost fully predictable from the plain letter. It also
has the largest training set and the lowest DER.

We therefore read the correlation as a plausible explanation of the ranking, not as a tested
predictor. A real test would compute the measures for a language not yet trained, predict its
DER, and then train the model. We leave that test to future work.

---

## 7. Discussion

AfriNorm addresses the gap named in Section 1: one reusable system that takes new languages
without changes to its shared code and scores every language the same way. Ewe, Bambara and Twi came from a second corpus and needed only a
loader, configuration files and a run script (Section 5.6). One joint model also served all five
AfriADR languages, with a lower DER than five separate models for every language at no extra
training cost (Section 5.2). The gain was modest, 5.1% on average, and consistent in direction
across three seeds. We therefore plan to release a joint model as the default (Section 9.1).

The hardest languages fail in an identifiable way. In Fon and Ghomálá', most words appear in
training with several spellings that differ in their tone marks. When a sentence needs a less
common spelling, the model usually falls back on the most common one (Section 5.7). The
complexity measures point the same way, though without statistical significance (Section 6).

These findings indicate where further gains are most likely. For Fon and Ghomálá',
the model needs more examples of each tone pattern in context, which more training text could
supply. A larger model may matter less: on Yorùbá, ByT5-base lowered DER by 6% but did not change
the ranking (Section 5.3). We did not train a larger model on Fon or Ghomálá', or add training
data for them, so this remains a hypothesis.

Our results also bear on a question raised in Section 2: whether large language models restore
diacritics better than trained systems. Toyin et al. (2026) found that many off-the-shelf large
language models outperformed specialised systems for Arabic and Yorùbá. Ayoola and Olukanmi
(2026) found a fine-tuned Yorùbá model slightly ahead of two commercial large language models.
In our comparison, the fine-tuned model was ahead on all five languages under one protocol, as
scored. The large language model also changed letters in most sentences, although its prompt
asked it not to, so its scores mix two kinds of error (Section 5.4). We tested only one
compressed model, with one prompt and no examples, so a few-shot prompt or a full-precision model
might narrow the gap.

Scores from different studies are also hard to compare. DER is defined differently across
studies, and our scores matched a published study only on word-level metrics (Section 5.5). One
encoding difference in the references raised the Ghomálá' CER by about half (Section 5.1). A model
that changes letters receives an inflated DER (Section 4.4). Scores for the same task can
therefore differ across papers for reasons unrelated to the models. Shared scoring code would make such comparisons easier to settle, including the one on large
language models. Reporting each system's SVR next to its DER would also reveal when a DER is
inflated.

### 7.1 Limitations

The test data are synthetic. AfriADR inputs were made by removing diacritics from clean text,
not collected from people who write without them. Real text may differ in spelling, punctuation
and partial use of marks, and the Bambara and Twi audit (Section 5.6) indicates how much real
corpora can differ. We did not test on naturally written text, so performance there could be
better or worse than reported.

Each score also rests on one reference sentence, and no speakers judged the output (Section
9.3). Where several spellings are acceptable, a correct alternative counts as an error, so the
error rates may overstate the real errors. In addition, sentences longer than 511 bytes were cut
(Section 4.2), and the marks beyond the cut always count as errors. These marks make up 1.6% of
the marked letters in the Wolof test set, 1.5% in Fon and 0.5% in Yorùbá. The cut therefore
raises DER by at most 0.016, 0.015 and 0.005, which cannot change the ranking. Scored only on the
part of each sentence before the cut, DER would be 0.074 instead of 0.089 for Wolof, 0.092
instead of 0.096 for Yorùbá and 0.322 instead of 0.330 for Fon (seeds 45 and 46).

Some estimates are less certain than others. The joint model was lower in 14 of 15
language-seed pairs, but with three seeds the gain cannot reach statistical significance
(p = 0.25 at best). The three Ewe seeds varied about ten times more than any AfriADR language,
so the Ewe result is much less precise than those in Table 2. The complexity analysis of
Section 6 was done after the results were known, used our own way of combining the measures and
covered only five languages, so it can suggest an explanation but not confirm one.

The comparisons with other approaches are limited as well. The BiLSTM-CRF beat ByT5 on Fon in
every seed, and we did not establish why. The large language model was tested in one compressed
version, with one prompt and no examples, and its individual outputs were not kept. Because it
changed letters in most sentences, the part of its gap that concerns the marks alone cannot be
measured (Section 5.4). Our own scores matched a published study on word-level metrics only
(Section 5.5), so our character-level scores may not be comparable with studies that define DER
differently.

The coverage of languages and models is also narrow. ByT5-base was tested on Yorùbá only.
Bambara and Twi could not be evaluated: a well-marked Bambara source exists but states no reuse
licence, and we found no consistently marked Twi source (Section 9.2).

### 7.2 Future work

Several next steps follow from these limits. The complexity measures could be tested as a
forecast: computed for a language before training, used to predict its DER, and then compared with the trained model's result. A speaker-led evaluation on naturally written text would establish how
well the benchmark scores carry over to real use. The comparison with large language models could
be repeated with few-shot prompts and full-precision models, keeping every output so that it can
be rescored with skeleton projection. A character-level alignment would remove the scoring
limitation of Section 4.4, and a longer length limit would remove the cut of long sentences. The
run scripts could read the configuration files directly, so that a new language would need no
run script of its own. The joint model could also be extended to Ewe and other new languages, and
to Bambara once the licence of its source is clear.

---

## 8. Conclusion

Diacritic restoration for African languages once had tools that covered many languages, but
neural systems have since been built mostly one language at a time. AfriNorm brings neural
restoration back into one open system whose shared code new languages reuse unchanged. Averaged
over five seeds, DER on the five AfriADR languages ranged from 0.0602 for Igbo to 0.387 for
Ghomálá', and every seed ranked the languages in the same order. Over three seeds, one joint
model lowered DER on every language, by 5.1% on average, at no extra training cost. As scored, a
large language model prompted without examples made more errors on all five languages, partly
because it changed the letters of most sentences. Ewe was added without changing the shared
code, while the Bambara and Twi texts carried too few marks to evaluate. In the two hardest
languages, most word errors fell on words that appeared in training with more than one marked
spelling. These results support a shared, extensible system for African diacritic restoration,
while its performance on naturally written text remains to be tested.

---

## 9. Reproducibility, Data Availability, and Ethics

### 9.1 Data and code availability

Every table and figure in this paper is generated from versioned result files by committed
scripts. `scripts/make_paper_tables.py` generates all tables, and `scripts/make_paper_figures.py`
generates Figures 1 to 7, from the files in `results/`. A test fails if a committed table
differs from what the script produces. Two sets of numbers in the text were computed by hand from
the same records: the compute totals in Section 9.4 and the earlier single-run correlations in
Section 6. The main sources are `results/train_5seed.json` (Tables 2
and 9), `results/extra_runs_summary.json` (Tables 3, 4 and 7),
`results/bilstm_crf_baseline_3seed.json` and `results/zeroshot_llm/` (Table 5),
`results/reproduce_ayoola_yad.json` and `results/reproduce_ayoola_yad_nfd.json` (Table 6),
`results/mafand_diacritic_coverage.json` (Table 8), `results/afriadr_diacritic_coverage.json`
(the AfriADR shares quoted in the caption of Table 8) and `results/error_analysis.json`
(Section 5.7).

The code, configurations, result files and documentation will be released in a public
repository under the [ACE organisation] on GitHub ([repository URL]) before publication. The
trained models will be released as one public collection on Hugging Face ([collection URL]).
The collection will hold the three joint models (seeds 42 to 44) and ten per-language models
(seeds 45 and 46 for each AfriADR language), under the Apache-2.0 licence, crediting AfriADR.
The default joint model will be the one with the best validation score. No Ewe model will be
released, because none was kept and MAFAND-MT allows only non-commercial use. Neither the
repository nor the models are public at the time of submission.

The AfriADR data are available at `huggingface.co/datasets/masakhane/AfriADR`, and the
MAFAND-MT data at `github.com/masakhane-io/lafand-mt`. AfriNorm does not redistribute either
corpus. Its loaders read the original data, and the repository keeps the scores and analysis
files needed to verify every claim in this paper.

### 9.2 Licensing

AfriADR is licensed under Apache-2.0, according to its dataset card. The MAFAND-MT dataset is
licensed under CC BY-NC 4.0. Its repository warns that the underlying news texts have their own
licences, and it contains two software licences that it does not reconcile. Anyone reusing
MAFAND-MT material should therefore review both the dataset licence and the licences of the
source texts. AfriNorm's own code is licensed under Apache-2.0.

We found a well-marked Bambara dictionary source, Bamádába, but did not use it, because its
repository states no reuse licence. We found no consistently marked Twi source.

### 9.3 Ethics and community involvement

This study used existing public text datasets. It did not involve human participants, new
annotation or personal data. The project records no institutional ethics review, and the authors
will confirm with their institution and the journal whether an exemption is required. No
language-community members were recruited to design or evaluate AfriNorm. Because several
spellings can be acceptable, review by speakers is needed before the system is used in practice.

### 9.4 Compute footprint

The run records hold 37.8 GPU-hours in total. Of these, 17.3 hours predate the final
experiments. They comprise 8.8 hours for the three-seed AfriADR runs, each on one A100 80GB GPU,
and 0.7 hours for an earlier Ewe run on the same type of GPU. The other 7.8 hours ran on a Tesla
T4: 4.3 hours for the first MAFAND-MT runs and 3.5 hours for early partial training. The final
experiments (seeds 45 and 46, the Ewe runs, ByT5-base and the joint model) took a further 20.0
hours on one A100 80GB. Smoke tests and server status queries on the same GPU took another 0.5
hours. The
BiLSTM-CRF baseline recorded 14.1 CPU-hours on a laptop, plus 2.2 hours for an earlier
two-language run. Laptop times varied with machine load: the same Igbo setting took 33 minutes
for one seed and 104 for another. These totals are a lower bound, because test runs, failed
runs, rescoring, the calibration run and the large language model runs were not all timed.
Appendix A reports the training time per language.

---

## References

**Verification note**: on 2026-10-19 every entry with a DOI was checked against its Crossref
record (authors, venue, volume, pages, year), and the arXiv entries against their arXiv pages.
Malema et al. (2022) has no Crossref record; its byline and journal follow the publisher page
as recorded on 2026-09-15, and its page range is still to be confirmed. Crossref dates Papineni et al. to 2001;
the proceedings are those of the 40th Annual Meeting of the ACL, held in 2002, which is the
year cited here.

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

@misc{grattafiori2024llama3,
  author       = {Grattafiori, Aaron and Dubey, Abhimanyu and Jauhri, Abhinav and others},
  title        = {The {Llama} 3 Herd of Models},
  howpublished = {arXiv:2407.21783},
  year         = {2024},
  doi          = {10.48550/arXiv.2407.21783}
}

@misc{huang2015bilstmcrf,
  author       = {Huang, Zhiheng and Xu, Wei and Yu, Kai},
  title        = {Bidirectional {LSTM-CRF} Models for Sequence Tagging},
  howpublished = {arXiv:1508.01991},
  year         = {2015},
  doi          = {10.48550/arXiv.1508.01991}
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

@misc{orife2020improving,
  author       = {Orife, Iroro and Adelani, David I. and Fasubaa, Timi and Williamson, Victor and Oyewusi, Wuraola Fisayo and Wahab, Olamilekan and Tubosun, Kola},
  title        = {Improving Yor{\`u}b{\'a} Diacritic Restoration},
  howpublished = {arXiv:2003.10564. AfricaNLP Workshop at ICLR 2020},
  year         = {2020},
  doi          = {10.48550/arXiv.2003.10564}
}

@inproceedings{papineni2002bleu,
  author    = {Papineni, Kishore and Roukos, Salim and Ward, Todd and Zhu, Wei-Jing},
  title     = {{BLEU}: a Method for Automatic Evaluation of Machine Translation},
  booktitle = {Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics},
  pages     = {311--318},
  year      = {2002},
  doi       = {10.3115/1073083.1073135}
}

@inproceedings{popovic2015chrf,
  author    = {Popovi{\'c}, Maja},
  title     = {{chrF}: character n-gram {F}-score for automatic {MT} evaluation},
  booktitle = {Proceedings of the Tenth Workshop on Statistical Machine Translation},
  pages     = {392--395},
  year      = {2015},
  doi       = {10.18653/v1/W15-3049}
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
@inproceedings{wolf2020transformers,
  author    = {Wolf, Thomas and Debut, Lysandre and Sanh, Victor and Chaumond, Julien and Delangue, Clement and Moi, Anthony and Cistac, Pierric and Rault, Tim and Louf, Remi and Funtowicz, Morgan and Davison, Joe and Shleifer, Sam and von Platen, Patrick and Ma, Clara and Jernite, Yacine and Plu, Julien and Xu, Canwen and Le Scao, Teven and Gugger, Sylvain and Drame, Mariama and Lhoest, Quentin and Rush, Alexander},
  title     = {Transformers: State-of-the-Art Natural Language Processing},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  pages     = {38--45},
  year      = {2020},
  doi       = {10.18653/v1/2020.emnlp-demos.6}
}

@article{xue2022byt5,
  author  = {Xue, Linting and Barua, Aditya and Constant, Noah and Al-Rfou, Rami and Narang, Sharan and Kale, Mihir and Roberts, Adam and Raffel, Colin},
  title   = {{ByT5}: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {10},
  pages   = {291--306},
  year    = {2022},
  doi     = {10.1162/tacl_a_00461}
}
```

---

## Appendices

### Appendix A: Hyperparameters and training configuration

Model: `google/byt5-small` (300M parameters), `max_length=512` for both input and target on
every language in Table 2, fine-tuned per language or jointly (Section 4.3). Optimizer, learning-rate
schedule, and warmup are Hugging Face `Seq2SeqTrainingArguments` defaults (`adamw_torch`, linear
decay, zero warmup steps, zero weight decay) — none of these were overridden for this paper's
results. Checkpoint evaluation and saving both run every epoch (`eval_strategy="epoch"`,
`save_strategy="epoch"`), with the single best checkpoint kept per run
(`load_best_model_at_end=True`, `save_total_limit=1`).

| Hyperparameter | Value |
|---|---|
| Base model | `google/byt5-small` (`google/byt5-base` for the Yorùbá comparison of Section 5.3) |
| Max sequence length (input and target) | 512 |
| Epochs | 5 (10 for Ewe, Section 4.2) |
| Train / eval batch size | 8 / 8 |
| Learning rate | 5e-4 |
| Optimizer | AdamW (`adamw_torch`, HF default) |
| LR schedule | Linear decay, no warmup (HF default) |
| Weight decay | 0.0 (HF default) |
| Checkpoint selection metric | Validation CER (Section 4.2); for the joint model, the plain average of per-language CER (Section 4.3) |
| Mixed precision | `bf16` (A100) |
| Seeds | 42 to 46 per language; 42 to 44 for the joint model, ByT5-base and Ewe |
| Hardware | 2x A100 80GB, single GPU per run (`CUDA_VISIBLE_DEVICES`) |
| `torch` / `transformers` / `accelerate` | 2.10.0+cu128 / 5.0.0 / 1.13.0 |

Wall-clock per seed varied by language with training-set size (Table 1): `bbj` averaged 15.7
minutes per seed, `ibo` 30.9, `fon` 36.3, `wol` 36.8, and `yor` 56.3 (mean of seeds 42 to 44,
`results/train_3seed.json`). One joint run took 169 to 173 minutes, and one ByT5-base Yorùbá run
77 minutes (`results/extra_runs_summary.json`).

### Appendix B: Full metric results

Table 2 reports DER, CER, diacritic F1 and SVR. Table B1 reports the remaining metrics of
Section 4.4 in the same form, as the mean and sample standard deviation over seeds 42 to 46.
Diacritic recall equals $1 - \text{DER}$ by construction (Section 4.4) and is listed for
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

The exact template used for the zero-shot Llama 3.3 70B baseline in Section 5.4, filled with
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

Referenced from Section 3.2. Isolates the effect of Unicode NFC normalization from an unrelated
decoding fix applied in the same development phase, on `bbj`, the language later found to have
the majority of its training rows stored in decomposed form (`PHASE1_TRAINING_RESULTS.md`).
This ablation predates the multi-seed protocol of Section 4.2 and uses a single training run, so
its absolute DER differs from Table 2's final `bbj` result; it isolates normalization's own
effect size only.

| Configuration | DER | CER | Diacritic F1 |
|---|---:|---:|---:|
| Without NFC normalization | 0.391 | 0.117 | — |
| With NFC normalization | 0.386 | 0.115 | 0.618 |

### Appendix E: Skeleton projection and the whitespace artifact

Seeds 45 and 46 saved each model's raw output as well as its projected output, so the effect of
skeleton projection (Section 3.4) can be read directly. Table E1 reports CER both ways, before and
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

Table F1 reports the word-level error analysis of Section 5.7 for all five languages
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
