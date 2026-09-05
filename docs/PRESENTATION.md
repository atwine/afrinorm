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

**1. Automated checks** — 64 hand-verified unit tests confirming the scoring math itself
is correct, independent of any model.

**2. Full-dataset training on real GPU hardware, all 5 languages** — not a demo, the actual
Phase 1 deliverable.

**3. We found a bug that was quietly wrecking almost every result, and proved it.** A
decoding setting meant to stop a broken model from looping was instead forbidding the model
from producing correct output for the vast majority of real sentences — confirmed directly by
removing it and re-measuring: error rates dropped 55-84% across the board once it was gone.
See [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md) for the full writeup.

---

## Slide 7 — Real results, all 5 languages, final numbers

| Language | Training examples | Diacritic error rate |
|---|---|---|
| **Igbo** | 6,998 | **0.06** — best result, ~94% accurate |
| Yorùbá | 6,644 | 0.10 |
| Wolof | 3,360 | 0.15 |
| Fon | 2,637 | 0.33 |
| Ghomálá' | 2,232 | 0.39 |

**Igbo restores diacritics with about 94% accuracy.** The full ranking, best to worst:
Igbo, Yorùbá, Wolof, Fon, Ghomálá'.

**We didn't just report these numbers — we explained them.** Using a published framework for
measuring how "hard" a language's diacritic system structurally is (Cohen & Pinter, 2026), two
findings line up with what actually happened: Igbo's diacritic marks are the most predictable
of the five (once you know a mark occurs, which one it is is almost never in doubt) — a
plausible reason it's the strongest result. Ghomálá' has the most distinct diacritic-marked
letter forms of any of the five languages *and* the smallest training set — "more to learn,
from less data" is a real, evidence-backed explanation, not a guess. Full breakdown:
[`COMPLEXITY_PROFILE.md`](../COMPLEXITY_PROFILE.md).

---

## Slide 8 — Questions to expect

**"Does it actually work?"**
Yes, and we can say exactly how well, per language, right now — not a vague "mostly."

**"Why not just use an LLM for this?"**
Published evidence is mixed: [Ayoola et al. (2026)](https://www.mdpi.com/2076-3417/16/12/6195)
found a specialized model narrowly ahead of GPT-5.2 and Gemini 3.1 Pro on YAD, while
[Toyin, Magdy, and Aldarmaki (2026; LREC; preprint 2025)](https://aclanthology.org/2026.lrec-1.40/)
found many off-the-shelf LLMs outperform specialized models on its Yorùbá MultiDiac evaluation.
So it is genuinely unsettled; AfriNorm's planned zero-shot-LLM baseline ([GitHub issue #5](https://github.com/atwine/afrinorm/issues/5), not yet run) will test it on this benchmark.

**"Isn't this already solved somewhere?"**
The core technique is published and known. What's missing — and what we built — is the
reusable, multi-language *package* around it. We're claiming the infrastructure, not the
underlying idea.

**"What's next?"**
We already explained why Igbo and Ghomálá' landed where they did (previous slide). Next:
train comparison baselines so these numbers aren't just standing alone, extend to more
languages, and package and publish (arXiv preprint + AfricaNLP workshop submission — see
`docs/design.html` Section 6-7).

---

## Links

- Full design & methodology: [`docs/design.html`](design.html)
- Phase 0 validation (eval harness, real-data checks): [`VALIDATION.md`](../VALIDATION.md)
- Phase 1 pipeline validation (smoke test): [`PHASE1_SMOKE_TEST.md`](../PHASE1_SMOKE_TEST.md)
- Phase 1 real training results (all 5 languages): [`PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md)
- Why Igbo is strongest and Ghomálá' weakest: [`COMPLEXITY_PROFILE.md`](../COMPLEXITY_PROFILE.md)
- Repository: [github.com/atwine/afrinorm](https://github.com/atwine/afrinorm)
