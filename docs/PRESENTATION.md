# AfriNorm

*What it is, why it matters, what we built — for presenting to colleagues.*

Full technical detail: [`docs/design.html`](design.html) (problem statement, methodology,
literature grounding, dataset survey, phased plan). This document is the short version.

---

## Slide 1 — The What

**AfriNorm restores missing accent marks (diacritics) in African-language text.**

Someone types on a normal keyboard:
> `Sugbon o daadaa`

AfriNorm turns it into the correct, fully-marked Yorùbá:
> `Ṣùgbọ́n ó dáadáa`

Works today for six languages: **Yorùbá, Igbo, Wolof, Fon, Ghomálá'** on the AfriADR
benchmark, plus **Ewe**, added without changing the shared code.

---

## Slide 2 — The Why, step 1: this isn't cosmetic

In these languages, diacritics aren't decoration — they carry meaning. Two words can look
identical without their marks and mean completely different things.

Text without marks isn't "less pretty." It's ambiguous, sometimes wrong.

---

## Slide 3 — The Why, step 2: it breaks everything downstream

Translation, text-to-speech, search — almost every language tool assumes correctly-marked
input. Most people actually type *without* the marks (no easy way to type them on a standard
keyboard).

Feed unmarked text into any of those tools and quality drops: worse translations, mispronounced
speech, missed search matches.

**Fix the marks first, and every tool built on top gets better — for free.**

---

## Slide 4 — The Why, step 3: the real gap

People have already built fixes for this — one language at a time, each from scratch, none of
them sharing code.

Want it for a sixth language? Write an entirely new model.

**There's no shared, reusable piece of infrastructure a new language can just plug into.**
That gap — not the underlying difficulty of the task — is the actual opening.

---

## Slide 5 — The Solution

One system, not one model per language:

- Reads text **one byte at a time**, not from a fixed word-list — no per-language vocabulary
  needed.
- Adding a new language = a config file, a data loader and a run script, not a new model built
  from zero. The shared training and scoring code stays unchanged.
- Same architecture the strongest recent single-language papers in this space converged on
  independently — we didn't invent the underlying method, we packaged it as reusable
  infrastructure. (Full literature grounding: `docs/design.html` Section 2.)

---

## Slide 6 — We didn't just claim it works

**1. Automated checks** — hand-verified unit tests confirming the scoring math itself
is correct, independent of any model.

**2. Full-dataset training on real GPU hardware, all 5 languages** — not a demo, the actual
Phase 1 deliverable.

**3. We found a bug that was quietly wrecking almost every result, and proved it.** A
decoding setting meant to stop a broken model from looping was instead forbidding the model
from producing correct output for the vast majority of real sentences — confirmed directly by
removing it and re-measuring: error rates dropped 55-82% in the three languages rescored once it was gone.
See [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md) for the full writeup.

---

## Slide 7 — Real results, all 5 languages, final numbers

| Language | Training examples | Diacritic error rate (mean of 5 seeds) |
|---|---|---|
| **Igbo** | 6,998 | **0.060** — best result, ~94% of marked letters right |
| Wolof | 3,360 | 0.087 |
| Yorùbá | 6,644 | 0.095 |
| Fon | 2,637 | 0.330 |
| Ghomálá' | 2,232 | 0.387 |

**Igbo restores about 94 of every 100 marked letters correctly.** The full ranking, best to
worst, is the same in all five seeds: Igbo, Wolof, Yorùbá, Fon, Ghomálá'. One joint model for
all five languages lowered the error rate on every language (5.1% on average, three seeds).

**We didn't just report these numbers — we explained them.** Using a published framework for
measuring how "hard" a language's diacritic system structurally is (Cohen & Pinter, 2026), two
findings line up with what actually happened: Igbo's diacritic marks are the most predictable
of the five (once you know a mark occurs, which one it is is almost never in doubt) — a
plausible reason it's the strongest result. Fon and Ghomálá' have the most distinct
diacritic-marked letter forms *and* the two smallest training sets, and the error analysis finds
the model failing exactly where a word has several tone spellings. "More to learn, from less
data" fits the evidence; with five languages the correlation is not statistically significant. Full breakdown:
[`COMPLEXITY_PROFILE.md`](../COMPLEXITY_PROFILE.md).

---

## Slide 8 — Questions to expect

**"Does it actually work?"**
Yes, and we can say exactly how well, per language, right now — not a vague "mostly."

**"Why not just use an LLM for this?"**
Published evidence is mixed: [Ayoola and Olukanmi (2026)](https://www.mdpi.com/2076-3417/16/12/6195)
found a specialized model narrowly ahead of GPT-5.2 and Gemini 3.1 Pro on YAD, while
[Toyin, Magdy, and Aldarmaki (2026; LREC; preprint 2025)](https://aclanthology.org/2026.lrec-1.40/)
found many off-the-shelf LLMs outperform specialized models on its Yorùbá MultiDiac evaluation.
On AfriADR, a zero-shot Llama 3.3 70B (4-bit, one prompt, no examples) had a far higher error
rate than AfriNorm on all five languages. It also changed letters in 57% to 83% of sentences,
which inflates its scores, so its gap on the marks alone is not measured. Few-shot prompts or a
full-precision model might narrow it.

**"Isn't this already solved somewhere?"**
The core technique is published and known. What's missing — and what we built — is the
reusable, multi-language *package* around it. We're claiming the infrastructure, not the
underlying idea.

**"What's next?"**
We already explained why Igbo and Ghomálá' landed where they did (previous slide). Next:
submit the journal paper (Language Resources and Evaluation), release the code and the
trained models, and extend to more languages once well-marked text with a clear licence is
available.

---

## Links

- Full design & methodology: [`docs/design.html`](design.html)
- Phase 0 validation (eval harness, real-data checks): [`VALIDATION.md`](../VALIDATION.md)
- Phase 1 pipeline validation (smoke test): [`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md)
- Phase 1 real training results (all 5 languages): [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md)
- Why Igbo is strongest and Ghomálá' weakest: [`COMPLEXITY_PROFILE.md`](../COMPLEXITY_PROFILE.md)
- Repository: [github.com/atwine/afrinorm](https://github.com/atwine/afrinorm)
