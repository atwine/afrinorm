# T6 — Add the automatic-metric-strictness caveat prominently to the write-up

**Difficulty:** simple-medium. **Needs GPU/Kaggle/API:** no — this is a documentation task,
no code or model changes. **Files touched:** `docs/design.html`, `PHASE1_TRAINING_RESULTS.md`,
possibly `README.md`.

## Background

`docs/design.html` Section 9 (audit findings) flags this, currently unfixed (search for
`"automatic-metric numbers may be stricter than reality"`):

> AfriADR's inputs are synthetic (diacritics mechanically stripped from clean text), not the
> partially-diacritized, code-switched, typo-laden text a real user types. Náplava et al.
> hand-checked their model's "errors" on real Czech text and found ~44% weren't errors at all
> — plausible variants or corrections of a flawed reference. The same could easily be true of
> a meaningful share of the 53%+ DER reported here.
>
> Why this belongs in the write-up, not just the risk list: the native-speaker pass added to
> this phase's action list isn't just due diligence — it may materially change how the
> headline numbers should be read, and a paper that reports automatic metrics without
> checking this is exactly what got called out in every comparable published system.

**Important — this finding's own text is now stale and needs correcting, not just copying.**
It cites "53%+ DER" — that was true when the finding was written, before the decoding-bug fix.
Final DER is now 0.06-0.39 (see `PHASE1_TRAINING_RESULTS.md`). The underlying concern (AfriADR
is synthetic, automatic metrics may be stricter than a native speaker would judge) still
applies regardless of the DER level — don't just delete the concern because the numbers
improved, but do fix the stale number when you restate it.

## What to do

0. **First, a gap worth fixing along the way**: Náplava et al. is mentioned by name in
   `docs/design.html` but has no citation link, unlike every other paper referenced in this
   file. Find the real paper (confirm title/authors/year/venue with a real search — this
   project has a habit of citing accurately, not from memory) and add it to Section 9's
   source list in the same `<a>` format as the others, the same way T1 added the Chen et al.
   (2024) citation.
1. In `docs/design.html`, mark this finding resolved (same `<s>...</s>` / `<b>Resolved</b>`
   pattern used for other resolved findings in this section — e.g. look at how the "Beats
   GPT-5.2/Gemini" finding nearby was marked resolved), and correct the stale "53%+ DER"
   reference to reflect the actual final numbers.
2. Add the caveat itself — clearly, not buried — to `PHASE1_TRAINING_RESULTS.md`. The most
   natural spot is its "What this means going forward" section (search for that heading) or
   a new short subsection near it. State plainly: these are automatic-metric numbers against
   a synthetic benchmark (diacritics mechanically stripped from clean text); a real user's
   actual undiacritized text (partially marked, code-switched, containing typos) is different
   from what AfriADR simulates, and a hand-check against real user text (or at minimum against
   real, messier examples) hasn't been done yet. Cite Náplava et al.'s ~44% finding on Czech
   as the reason this isn't a hypothetical concern.
3. Optional but good practice: if `README.md`'s "Status / roadmap" section states the DER
   numbers as if they were settled ground truth with no caveat, consider a one-line pointer
   to this caveat there too — but don't overdo it; the full explanation belongs in
   `PHASE1_TRAINING_RESULTS.md`, not repeated everywhere.
4. Do **not** attempt the actual native-speaker hand-check yourself — that requires real human
   annotators and is out of scope for this task (and for any single agent). This task is only
   about stating the caveat honestly in the write-up, not resolving it.

## Done means

- The audit finding in `docs/design.html` is marked resolved and its "53%+ DER" reference is
  corrected to the current final numbers.
- `PHASE1_TRAINING_RESULTS.md` states the caveat clearly, citing the real reasoning (synthetic
  benchmark vs. real user text) and the real supporting citation (Náplava et al.), not just a
  vague "results may vary" hand-wave.
- HTML tags stay balanced in `docs/design.html` after your edit.
- No `src/` or test changes — this is a pure documentation task.
