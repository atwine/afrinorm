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

Works today for five languages: **Yorùbá, Igbo, Wolof, Fon, Ghomálá'**.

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
- Adding a new language = a config file + example sentences, not a new model built from zero.
- Same architecture the strongest recent single-language papers in this space converged on
  independently — we didn't invent the underlying method, we packaged it as reusable
  infrastructure. (Full literature grounding: `docs/design.html` Section 2.)

---

## Slide 6 — We didn't just claim it works

**1. Automated checks** — 35+ hand-verified unit tests confirming the scoring math itself
is correct, independent of any model.

**2. Full-dataset training on real GPU hardware, all 5 languages** — not a demo, the actual
Phase 1 deliverable, with results measured and reported honestly, including two real bugs
caught and fixed mid-run rather than papered over. See
[`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md) for the full writeup.

---

## Slide 7 — Real results, all 5 languages

| Language | Training examples | DER: before → after |
|---|---|---|
| **Wolof** | 3,360 | **1.00 → 0.34** — best result, one test sentence an exact match |
| Yorùbá (fixed) | 6,644 | 1.00 → 0.53 |
| Igbo | 6,998 | 1.00 → 0.74 |
| Fon | 2,637 | 1.00 → 0.74 |
| Ghomálá' | 2,232 | 1.00 → 0.77 |

**Wolof cut its diacritic error rate by two-thirds.** One test sentence came back an exact,
character-for-character match to the correct Wolof.

**We caught our own bug, fixed it, and re-ran the numbers.** Yorùbá initially scored worse
than Igbo despite similar training data — investigating why found that 52% of its outputs
were being cut off mid-sentence by a length limit that was too tight for Yorùbá's heavier
accent-mark encoding. We checked a second suspect (a recurring capitalization glitch) first
and ruled it out — it only moved the error rate by 3-8%. The length limit was the real cause.
Fixed it, retrained, and confirmed: truncation dropped from 52% to 3%, and Yorùbá's error
rate improved from 0.68 to **0.53** — now clearly ahead of Igbo despite similar data, which is
what the original data-volume theory predicted all along, once the bug wasn't distorting the
number.

Yorùbá still trails Wolof even fixed — likely genuine diacritic complexity (Yorùbá scored
worst of all 5 languages on a diacritic-density check run before any training happened at
all), not an artifact this time.

---

## Slide 8 — Questions to expect

**"Does it actually work?"**
Partially, and we can say exactly how well, per language, right now — not a vague "mostly."

**"Why not just use an LLM for this?"**
Tested against the literature: a smaller, purpose-built model beat general-purpose LLMs
(GPT-5.2, Gemini 3.1 Pro) on this exact task in a recent published head-to-head. Bigger isn't
automatically better for a narrow, well-defined task.

**"Isn't this already solved somewhere?"**
The core technique is published and known. What's missing — and what we built — is the
reusable, multi-language *package* around it. We're claiming the infrastructure, not the
underlying idea.

**"What's next?"**
We checked whether Fon had the same length-limit issue Yorùbá had — it didn't fix Fon the way
it fixed Yorùbá, which points to a different, more specific decoding bug now under
investigation. Then: comparison baselines, extend to more languages, package and publish
(arXiv preprint + AfricaNLP workshop submission — see `docs/design.html` Section 6-7).

---

## Links

- Full design & methodology: [`docs/design.html`](design.html)
- Phase 0 validation (eval harness, real-data checks): [`VALIDATION.md`](../VALIDATION.md)
- Phase 1 pipeline validation (smoke test): [`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md)
- Phase 1 real training results (all 5 languages): [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md)
- Repository: [github.com/atwine/afrinorm](https://github.com/atwine/afrinorm)
