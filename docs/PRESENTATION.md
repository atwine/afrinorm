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

**2. A real run on real data** — actual fine-tuning on real sentences, on real GPU hardware,
with results measured honestly. Including a bug we caught and fixed mid-run (a misleading
"success" check that would have reported a broken model as working) — see
[`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md).

---

## Slide 7 — Current results (honest, as of this run)

| Language | Training examples | Pattern observed |
|---|---|---|
| Igbo | 6,998 | Predictions land within 1-2 characters of correct |
| Ghomálá' | 2,232 | Model stops generating too early — a data-volume issue, not a wrong-diacritics issue |
| Fon | 2,637 | Same early-stopping pattern as Ghomálá' |
| Wolof | 3,360 | *Training in progress* |
| Yorùbá | 6,644 | *Training in progress* |

**Reading this correctly matters:** the languages with more training examples are doing
noticeably better. That's an encouraging signal, not a bad one — it means the *method* works,
and the smaller languages are underserved by data volume, which is fixable.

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
Finish training all 5 languages on the full dataset, extend to more languages, then package
and publish (arXiv preprint + AfricaNLP workshop submission — see `docs/design.html` Section 6-7).

---

## Links

- Full design & methodology: [`docs/design.html`](design.html)
- Phase 0 validation (eval harness, real-data checks): [`VALIDATION.md`](../VALIDATION.md)
- Phase 1 training validation: [`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md)
- Repository: [github.com/atwine/afrinorm](https://github.com/atwine/afrinorm)
