# T2 — Soften the "beats GPT-5.2/Gemini" claim; cite the counter-finding

**Difficulty:** trivial. **Needs GPU/Kaggle/API:** no.
**Files touched:** `docs/design.html`, `docs/PRESENTATION.md`, `docs/presentation.html`.

## Background

`docs/design.html` Section 9 (audit findings) flags this, currently unfixed (search for
`"Beats GPT-5.2/Gemini"`):

> The slide deck's answer to "why not just use an LLM" rests on one paper (Ayoola et al.,
> 2026) where the specialized model won "slightly." An independent Yorùbá study (Toyin et al.,
> 2025) found many off-the-shelf LLMs outperform specialized diacritization models.

The current claim ("a smaller, purpose-built model beat GPT-5.2 and Gemini 3.1 Pro on this
exact task in a recent published head-to-head") appears in three places and needs the same
nuance added to all three:

1. `docs/design.html` — the audit finding itself (mark it addressed, same pattern as other
   resolved findings in that file — see how `<s>...</s>` is used elsewhere).
2. `docs/PRESENTATION.md` — Slide 8, the "Why not just use an LLM for this?" answer.
3. `docs/presentation.html` — the matching HTML slide (search for `"Why not just use an LLM"`)
   — keep this and `docs/PRESENTATION.md` saying the same thing, just in each file's own
   format (Markdown vs. HTML slide markup).

## What to do

1. Find the real Toyin et al. (2025) paper (confirm title/authors/venue with a real search —
   don't invent a citation) — an independent Yorùbá-specific study finding many off-the-shelf
   LLMs actually outperform specialized diacritization models.
2. Rewrite the "why not just use an LLM" answer in all three files to present **both** findings
   honestly instead of only the favorable one — something like: one published head-to-head
   found a specialized model narrowly beating GPT-5.2/Gemini 3.1 Pro, but an independent
   Yorùbá-specific study found the opposite for many LLMs, so this is genuinely unsettled in
   the literature — and AfriNorm's own planned zero-shot-LLM baseline (tracked as GitHub issue
   #5, not yet run) is what will actually settle it for this specific benchmark, not this
   citation alone.
3. Keep the tone matter-of-fact, not defensive — this project's whole ethos (see
   `CHANGELOG.md`, `PHASE1_TRAINING_RESULTS.md`) is reporting findings honestly, including
   ones that complicate the story.

## Done means

- All three files say the same thing, each in its own format.
- The audit finding in `docs/design.html` is marked resolved, not just fixed silently.
- Both papers are real, correctly cited, and the claim doesn't overstate what either found.
- HTML tags stay balanced in both `.html` files after your edit.
