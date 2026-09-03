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
| Igbo | 6,998 | 1.00 → 0.74 |
| Yorùbá | 6,644 | 1.00 → 0.68 |
| Fon | 2,637 | 1.00 → 0.77 |
| Ghomálá' | 2,232 | 1.00 → 0.77 |

**Wolof cut its diacritic error rate by two-thirds.** One test sentence came back an exact,
character-for-character match to the correct Wolof.

**We corrected our own early read on this.** After the first 3 languages, "more training
data → better results" looked like the story. It doesn't survive the full picture — Yorùbá
has almost as much data as Igbo but performs like the smallest languages. The more likely
factor: Yorùbá's diacritics are simply the most complex of the five (confirmed independently
in Phase 0). We're saying this plainly rather than only reporting the flattering half.

**We checked a recurring capitalization glitch as a possible source of inflated scores — and
it mostly wasn't.** Measured directly against every real test prediction: capitalization
moves the error rate by only 3-8%, not the "top priority" it first looked like. The real
finding: **52% of Yorùbá's outputs are cut off mid-sentence** (vs. 5% for Wolof) — almost
certainly a length-limit setting that's too tight for Yorùbá specifically. That's the concrete
next fix, not capitalization.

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
Fix Yorùbá's output-truncation issue — confirmed as the main problem, not capitalization —
train comparison baselines, extend to more languages, then package and publish (arXiv
preprint + AfricaNLP workshop submission — see `docs/design.html` Section 6-7).

---

## Links

- Full design & methodology: [`docs/design.html`](design.html)
- Phase 0 validation (eval harness, real-data checks): [`VALIDATION.md`](../VALIDATION.md)
- Phase 1 pipeline validation (smoke test): [`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md)
- Phase 1 real training results (all 5 languages): [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md)
- Repository: [github.com/atwine/afrinorm](https://github.com/atwine/afrinorm)
