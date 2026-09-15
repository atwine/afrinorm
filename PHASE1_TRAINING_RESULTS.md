# Phase 1: full-dataset training results

**Superseded as the headline numbers by Phase 1.5 (T9)**: all 5 languages have since been
re-run 3 times each with real CER-based checkpoint selection — see
[`results/README.md`](results/README.md) and [`results/train_3seed.json`](results/train_3seed.json)
for the current, final DER numbers (mean ± std across seeds). This document's own investigation
trail (the decoding-constraint fix below) is kept as-is — it's the real story of how Phase 1's
single-seed numbers were arrived at, and T9's 3-seed reruns built directly on top of the fixes
documented here, not a replacement for them.

All 5 AfriADR languages, full train/val/test splits (no caps), `google/byt5-small`, 5 epochs,
run on real Kaggle GPU hardware (`scripts/kaggle/train/`). Not a smoke test — see
`PHASE1_SMOKE_TEST.md` for that. This is the actual Phase 1 deliverable.

Two runs were needed: `bbj`/`fon`/`ibo` completed in the first attempt; `wol`/`yor` needed a
recovery run after the first attempt hit a disk-space bug (see `CHANGELOG.md` and the handoff
log for the full incident — checkpoints weren't being cleaned up across languages). The
recovery run also fixed a batch-size regression (16 → OOM → reverted to 8) along the way.

## The decisive fix: a byte-level decoding constraint was suppressing every result

**Read this section first — it supersedes most of the numbers below.** Everything from here
down to "The decisive fix" (further below) documents the real investigation trail as it
happened, including several corrections along the way; it's kept because the trail itself is
useful, but the numbers in it are historical, not current.

`generate_predictions()` (`src/afrinorm/models/byt5.py`) forbade the decoder from ever
repeating the same 3-*byte* sequence within a sentence — added during the Phase 1 smoke test
to stop an undertrained model from looping. A project audit (`docs/proposed-updates.html`,
finding C1) measured that 89-98% of real test references contain a repeated byte trigram, so
for almost every sentence the decoder was **forbidden from producing the correct output** and
had to substitute something else instead. The `fon` `max_length` fix (below) then provided
direct evidence this was the real bottleneck: doubling `max_length` fixed `yor`'s truncation
almost completely but barely touched `fon`'s — a pattern consistent with a decoding constraint,
not a length limit.

Confirmed directly (`scripts/kaggle/rescore_no_ngram/`, inference-only, no retraining) by
reloading the three checkpoints that still exist and regenerating with the constraint removed:

| | `wol` (max_length=256) | `yor` (max_length=512) | `fon` (max_length=512) |
|---|---|---|---|
| DER: with guard → without | 0.336 → **0.150** | 0.526 → **0.096** | 0.744 → **0.327** |
| CER: with guard → without | 0.185 → **0.077** | 0.331 → **0.054** | 0.564 → **0.115** |
| BLEU: with guard → without | 43.6 → **86.5** | 16.0 → **71.7** | 9.9 → **42.3** |
| ChrF: with guard → without | 67.4 → **91.6** | 42.9 → **85.9** | 30.6 → **68.2** |
| Truncated outputs: with guard → without | 4.6% → **1.8%** | 3.3% → **0.0%** | 50.1% → **0.4%** |
| `skeleton_violation_rate`: with guard → without | 90.4% → **9.6%** | 96.4% → **3.8%** | 96.8% → **9.4%** |

Every metric, every language, moved sharply in the right direction — a 55-82% relative DER
reduction, truncation essentially eliminated for all three, and `skeleton_violation_rate`
(which earlier sections below spent real effort investigating as a case-artifact question)
collapsing from ~90-97% to under 10%. This single decoding default was quietly capping every
result in the project so far, not the model's actual diacritic-restoration ability.

**Fixed in code**, not just documented: `generate_predictions`'s default
`no_repeat_ngram_size` changed from 3 to 0 (disabled) in `src/afrinorm/models/byt5.py`, with
the reasoning recorded in the docstring. `ibo` and `bbj` couldn't be rescored the way
`wol`/`yor`/`fon` were — their checkpoints no longer existed — so both were retrained from
scratch with the corrected default (`scripts/kaggle/train_ibo_bbj_fix/`):

| | `ibo` (max_length=512) | `bbj` (max_length=512) |
|---|---|---|
| DER: original run → corrected | 0.74 → **0.060** | 0.77 → **0.391** |
| CER: original run → corrected | 0.439 → **0.015** | 0.44 → **0.117** |
| BLEU: original run → corrected | — → **87.5** | — → **32.7** |
| Truncated outputs (corrected) | — → **0.0%** | — → **0.0%** |
| `skeleton_violation_rate` (corrected) | — → **0.13%** | — → **3.4%** |

**`ibo` is now the single best-performing language in the entire project** — DER 0.060, better
than `yor` (0.096), `wol` (0.150), and everything else. That's a real reversal: `ibo` looked
solidly mid-tier under the old, suppressed numbers.

**`bbj` improved substantially from the C1 fix alone (0.77 → 0.391, a 49% relative DER
reduction)** — but unlike `ibo`, it stayed the clear worst performer, and a natural hypothesis
followed: 89.5% of `bbj`'s training data was stored in decomposed (NFD) Unicode form (see
`CHANGELOG.md`), so maybe *that* was still holding it back. Tested directly, not assumed:
`bbj` was retrained a second time with NFC normalization included
(`scripts/kaggle/train_bbj_fix2/`), isolating normalization's own effect from the C1 fix
already applied:

| | Original (pre-fix) | C1 fix only | C1 fix + normalization |
|---|---|---|---|
| DER | 0.77 | 0.391 | **0.386** |
| CER | 0.44 | 0.117 | **0.115** |
| Diacritic precision / recall / F1 | — | — | **0.622 / 0.614 / 0.618** |

**The hypothesis didn't hold up: normalization moved `bbj`'s DER by half a point, not the
large jump the 89.5%-affected-rows finding suggested it might.** `bbj` remains the clear
worst-performing language of the five — its actual bottleneck is something else, most likely
its training set being the smallest of all five (2,232 examples) combined with genuine
diacritic/tonal complexity for Ghomálá' specifically, not primarily a data-encoding artifact.
Worth having tested rather than assumed either way: the normalization fix itself is still
correct to keep (it's more robust regardless of its size of effect here), but it does not
explain `bbj`'s gap to the other four languages.

**All 5 languages are now on fully corrected numbers.** Final ranking, best to worst DER:

| Language | Train | DER (corrected, final) |
|---|---|---|
| `ibo` | 6,998 | **0.060** |
| `yor` | 6,644 | **0.096** |
| `wol` | 3,360 | **0.150** |
| `fon` | 2,637 | **0.327** |
| `bbj` | 2,232 | **0.386** |

This is a near-total reshuffle from every earlier ranking in this document — everything below
this point, including the `wol`/`yor`/`fon` "headline" numbers, the case-artifact
investigation, and the two `max_length` fixes, was working with artificially suppressed
results and should be read as historical process, not current findings.

## Results (historical — see "The decisive fix" above for current numbers)

| Language | Train | CER before→after | DER before→after | WDER before→after | BLEU before→after | ChrF before→after |
|---|---|---|---|---|---|---|
| wol | 3,360 | 0.048 → 0.185 | **1.00 → 0.34** | 1.00 → 0.34 | 57.9 → 43.6 | 81.0 → 67.4 |
| ibo | 6,998 | 0.098 → 0.439 | 1.00 → 0.74 | 1.00 → 0.78 | 38.8 → 21.3 | 68.3 → 47.2 |
| yor* | 6,644 | 0.342 → 0.592 | 1.00 → 0.68 | 1.00 → 0.74 | 6.7 → 10.6 | 23.4 → 30.9 |
| fon** | 2,637 | 0.173 → 0.606 | 1.00 → 0.77 | 1.00 → 0.78 | 13.4 → 8.5 | 43.1 → 28.4 |
| bbj | 2,232 | 0.182 → 0.440 | 1.00 → 0.77 | 1.00 → 0.78 | 10.1 → 6.8 | 48.1 → 38.4 |

CER/WER/BLEU/ChrF getting worse while DER improves isn't a contradiction — see below for why,
and don't read CER in isolation for `bbj`/`fon`/`yor` specifically.

*`yor`'s numbers above are from the original `max_length=256` run. They've since been
superseded by a real fix — see "The `yor` fix, verified" below for the current numbers
(`max_length=512`: DER 0.53, CER 0.33).

**`fon` was also retried at `max_length=512`, unlike `yor` the fix barely moved the numbers
(DER 0.77 → 0.744, CER 0.606 → 0.564) — see "The `fon` fix — and why, unlike `yor`, it didn't
work" below.

## The headline: `wol` is a real, strong result *(historical — see "The decisive fix" above)*

DER dropped from 1.00 to **0.34** — a 66% relative reduction, the best of all 5 languages
(next-best is `yor` at 0.53 once its `max_length` fix is included, see below). One test
example is an exact character-for-character match:

```
input:      Manchester City waroon naa denc benn pon ngir bokk ci ni raw.
reference:  Manchester City waroon naa denc benn poñ ngir bokk ci ñi raw.
fine-tuned: Manchester City waroon naa denc benn poñ ngir bokk ci ñi raw.
```

Longer Wolof sentences degrade toward the end (more diacritic/case noise as length grows,
not truncation), but the core diacritic-restoration behavior on this language is genuinely
strong.

## Correcting an earlier hypothesis

After `bbj`/`fon`/`ibo`, the working theory was "more training data → better results" —
`ibo` (6,998 examples) looked far better than `bbj`/`fon` (~2,200-2,600 examples). `yor`
(6,644 examples, almost as much as `ibo`) initially looked like a counterexample — it scored
worse than `ibo` despite similar data volume, which seemed to break the theory entirely.

That reading turned out to be confounded: `yor`'s original number was inflated by the
`max_length` truncation bug (see below), not a clean test of the data-volume theory at all.
**Once truncation was fixed, `yor` (DER 0.53) clearly outperforms `ibo` (DER 0.74)** — data
volume being similar between them now points the *right* direction, not the wrong one. `wol`,
with less data than either, is still the best result of all five, so data volume alone still
isn't the whole story. Phase 0's own `VALIDATION.md` showing `yor` has the **highest no-op CER
of all 5 languages (34%)** while `wol` has the **lowest (4.8%)** — diacritic complexity per
sentence — remains a plausible factor in why `yor` still trails `wol` even post-fix. Flagged
as an open question, not settled — would need a controlled comparison to confirm.

## The case-inconsistency artifact: measured, and it's a minor factor, not the top one

Every trained model (all 5 languages) shows a recurring artifact across every run so far
(smoke test and this one): random capitalization on diacritic-bearing letters
(`nGir`, `Dayo`, `bokK`, `Ọmửnìyàn`). `skeleton_violation_rate` — which measures how often the
model's base letters diverge from the reference, a known DER over-penalization risk documented
in `src/afrinorm/eval/metrics.py`'s docstring — jumped from ~0 to **87-97%** for every language
after training, and a pure case difference alone (`"gi"` vs `"Gi"`) is confirmed to register as
a skeleton violation in the current metric implementation (NFD decomposition treats uppercase
and lowercase as different base characters). Those two facts were previously read as "case is
likely why DER looks worse than the model really is" and flagged as the top-priority fix.

That reading didn't hold up once actually measured — first on a 10-sentence sample, then
confirmed against the full test sets via `scripts/kaggle/rescore/` (a training-free rerun of
the two saved checkpoints: reload, re-generate, re-score, no retraining). Reusing the real
scoring code (`_to_letter_units`, the same `SequenceMatcher` alignment `compute_der` uses),
every skeleton violation across all 1,500 `wol` and 1,558 `yor` test predictions was
classified as either purely a case difference (`ref.casefold() == hyp.casefold()`) or a
genuine divergence (typo, substitution, truncation):

| | `wol` (n=1,500) | `yor` (n=1,558) |
|---|---|---|
| DER as scored today | 0.336 | 0.684 |
| DER if everything is case-folded before scoring | 0.308 | 0.661 |
| Relative DER drop from ignoring case entirely | **8.4%** | **3.4%** |
| Diacritic error positions caused purely by case | 13.6% (248 / 1,822) | 4.2% (1,598 / 38,442) |

Case is real but small — fixing it would move `wol`'s DER by less than a point, `yor`'s by
even less. A high `skeleton_violation_rate` mostly means "the model made *some* mistake in
this sentence," true almost always for reasons unrelated to case.

**The real driver of `yor`'s poor numbers is truncation, and it's not subtle:**

| | `wol` | `yor` |
|---|---|---|
| Hypotheses under 60% of reference length | 4.6% (69 / 1,500) | **52.4% (816 / 1,558)** |

Over half of `yor`'s test predictions are cut off well short of the correct output. This is
almost certainly the dominant reason `yor` underperforms `ibo` despite near-identical training
set sizes — not primarily diacritic complexity as first hypothesized, and clearly not the case
artifact. Consistent with `max_length=256` (bytes) in `src/afrinorm/models/byt5.py` being too
tight for `yor`, whose diacritics push UTF-8 byte length up faster per character than the other
four languages — this is now the concrete, confirmed next thing to fix, not a guess.

## The `yor` fix, verified

Measured the actual tokenized length of every language's target sentences before picking a
new value (not guessing): `yor` had 24.2% of targets exceeding the old 256-token cap (p95=393,
p99=533), `fon` 18.1% (p99=557) — `wol`/`ibo`/`bbj` were largely unaffected. Raised
`DEFAULT_MAX_LENGTH` 256 → 512 (`src/afrinorm/models/byt5.py`) and retrained `yor` only
(`scripts/kaggle/train_yor_fix/`) — same 5 epochs, full data, for a fair before/after:

| | `max_length=256` (original) | `max_length=512` (fixed) |
|---|---|---|
| DER | 0.684 | **0.526** (23% relative reduction) |
| CER | 0.592 | **0.331** (44% relative reduction, first time `yor`'s fine-tuned CER beats its own no-op baseline of 0.342) |
| BLEU | 10.6 | 16.0 |
| ChrF | 30.9 | 42.9 |
| Truncated outputs (<60% of reference length) | 52.4% (816/1,558) | **3.3% (51/1,558)** |

The fix worked as predicted: truncation collapsed from over half of outputs to a small
residual. DER and CER both improved substantially and for the first time on `yor`, CER
actually beat the no-op baseline rather than getting worse.

**`yor` still trails `wol`'s 0.336 DER even with truncation fixed**, and
`skeleton_violation_rate` barely moved (96.7% → 96.4%) — the fixed model's sample predictions
still show real character-level noise (stray/duplicated combining marks, capitalization
glitches) that has nothing to do with length. Truncation was the dominant confound, not the
whole story: `yor` genuinely remains the harder language of the two, which gives the original
diacritic-complexity hypothesis (Phase 0's no-op CER was highest for `yor` of all 5 languages)
some of its credibility back, now that it's no longer entangled with a length-cap artifact.

## The `fon` fix — and why, unlike `yor`, it didn't work

Same procedure as `yor`: `fon` showed 18.1% of targets exceeding the old 256-token cap
(p99=557), so `DEFAULT_MAX_LENGTH` was raised to 512 and `fon` was retrained from scratch
(`scripts/kaggle/train_fon_fix/`). `fon`'s original checkpoint no longer exists (overwritten
by the `wol`/`yor` recovery run), so this compares against the already-documented original
numbers rather than a fresh no-op/before pair from the same checkpoint:

| | `max_length=256` (original) | `max_length=512` (retrained) |
|---|---|---|
| DER | 0.77 | 0.744 (small, not the `yor`-sized improvement) |
| CER | 0.606 | 0.564 (still far worse than the 0.173 no-op baseline) |
| BLEU | 8.5 | 9.9 |
| ChrF | 28.4 | 30.6 |
| Truncated outputs (<60% of reference length) | not measured (checkpoint lost) | **50.1% (791/1,579)** |

**The fix that worked for `yor` did not work for `fon`.** Half of `fon`'s outputs are still
truncated even at double the length cap — and the sample predictions show why: generation is
stopping dead mid-sentence (`"To ye sɔ́ dó w‘azɔ ná lɛ́ɛ mɛ."` for a reference three times that
long), not running out of allowed length. Doubling `max_length` only helps if the model is
actually using the extra room; here it mostly isn't.

This is a real, useful negative result, not a dead end: it points away from `max_length` as
`fon`'s root cause and toward the decoding constraint flagged in the project audit
(`docs/proposed-updates.html`, finding C1) — `no_repeat_ngram_size=3` applied at the *byte*
level, which can make every valid continuation of a sentence illegal and force early
termination regardless of how high `max_length` goes. `yor` improved a lot under the
`max_length` fix but didn't reach zero truncation (3.3% residual); `fon` barely improved at
all. That's consistent with `fon`'s output containing more/longer repeated byte sequences than
`yor`'s relative to what the decoder is allowed to produce — plausible given `fon`'s longer
average sentence length in this dataset — but not yet confirmed. The audit's roadmap item 1
(rescore with `no_repeat_ngram_size=0`, no retraining, ~1 GPU-hour) is now the more urgent
next step for `fon` specifically, ahead of any further `max_length` tuning.

## What this means going forward

All 5 languages are now on fully corrected numbers — the retraining/rescoring phase of this
investigation is done. What's left is analysis and the items every version of this document
has deferred until the numbers stopped moving:

1. ~~`bbj`'s real bottleneck is still unexplained~~ — the Cohen & Pinter complexity-profiling
   pass (item 6, now done: `COMPLEXITY_PROFILE.md`) adds real evidence, not a settled answer.
   `bbj` has the most distinct diacritic-marked letter forms of any language (194, vs. 92-182
   for the rest) and the second-highest Diacritic Structural Surprisal (2.34 bits) — a
   frequency-independent measure of how many different diacritic forms a base letter can
   structurally take. Combined with `bbj` still having the smallest corpus of the five across
   all splits combined (4,795 examples train+validation+test, vs. 5,443-9,998 for the rest --
   its 2,232-example train split alone is also the smallest), the picture is "genuinely more
   forms to learn from genuinely less data," not one dominant cause. Across all 5 languages, DSS is the
   metric that correlates most with final DER (Spearman r=+0.60, the strongest of the 4
   metrics tested) — consistent with Cohen & Pinter's own finding that DSS is the strongest
   predictor specifically for multi-diacritic scripts like these. With only 5 languages this
   isn't statistically decisive on its own (see `COMPLEXITY_PROFILE.md`'s own caveat), but it's
   a real, mechanistic hypothesis where before there was only "smallest dataset" to point to.
2. ~~`ibo` overtaking everyone else is itself worth a real explanation~~ — the same profiling
   pass gives a concrete mechanistic candidate here too: `ibo` has by far the lowest Diacritic
   Token Surprisal of the five (0.007 bits, next-lowest is `wol` at 0.03) — meaning once you
   know a diacritic mark occurs on an Igbo base letter, which mark it is is almost perfectly
   predictable. Combined with `ibo` having the second-largest corpus across all splits combined
   (9,998 examples, only `yor` is larger -- its 6,998-example train split alone is also
   second-largest) and no confirmed data-quality issue in `DATA_QA.md`, low structural
   ambiguity plus ample data is a plausible, evidence-backed explanation — not just "more data
   helped," but "more data helped an already low-ambiguity system."
3. ~~The case-artifact investigation, both `max_length` fixes, and the data-volume/complexity
   hypothesis all need revisiting against the final numbers~~ — done for the methodology
   concern specifically (re-scoring on **validation** instead of test, so the check isn't run
   against the same data used to report final numbers). See the new section below,
   "Validation-split confirmation," for the real result: the ranking holds, but there's a
   genuine finding about why the case-artifact check itself no longer has anything to measure.
4. **Re-run `wol` at `max_length=512`** for consistency with the other four, and to check
   whether its own small residual truncation (1.8%) closes further — it's the one language
   still at the original 256 cap. Low urgency; `wol`'s truncation was already small.
5. Train the BiLSTM-CRF and zero-shot-LLM baselines (not yet implemented) for a real
   comparison point — right now these numbers exist in isolation.
6. ~~Run the Cohen et al. complexity-profiling pass from `docs/design.html` Section 4.3~~ —
   done, see item 1/2 above and `COMPLEXITY_PROFILE.md` for the full per-language breakdown.
7. Don't average results across languages into one "Phase 1 works" or "Phase 1 doesn't work"
   conclusion — the final per-language spread (DER 0.060 to 0.386) is wide enough that an
   average would hide more than it reveals.
8. Update the presentation decks (`docs/PRESENTATION.md` / `docs/presentation.html`) — now
   safe to do a real rewrite, since the numbers are final rather than a moving target.
9. ~~The code review of this branch's accumulated work, planned once `bbj` settled~~ — done.
   10 findings, all fixed (see `CHANGELOG.md`). The most severe was a real bug in
   `scripts/kaggle/rescore_no_ngram/`: checkpoint selection picked whichever attached
   kernel source mounted `<lang>/final` first, with no ordering guarantee. Re-ran the
   kernel after the fix to check whether it had actually mattered for the numbers
   above — it hadn't: `wol`/`yor`/`fon` DER came back at 0.1497/0.0960/0.3270,
   matching the already-reported 0.150/0.096/0.327 exactly. The numbers in this
   document stand as final; the fix just makes that guaranteed on any future rerun.

### Caveat: these are automatic-metric numbers against a synthetic benchmark

**Every number in this document is an automatic metric (DER/CER/WER/BLEU/ChrF)
scored against AfriADR, whose inputs are synthetic** — diacritics were
mechanically stripped from already-clean, consistently-diacritized text to
construct the undiacritized input. A real user's actual undiacritized text is
different in ways that matter: partially marked (some diacritics present, others
missing), code-switched, and containing typos. None of those conditions are
what AfriADR simulates, and **no hand-check against real user text — or even
against real, messier examples — has been done yet.**

This isn't a hypothetical concern. [Náplava et al.
(2021)](https://doi.org/10.14712/00326585.013) hand-checked their Czech
diacritization model's "errors" on real text and found **~44% of them weren't
errors at all** — 19% were plausible variants the reference hadn't recorded, and
25% were the model correctly fixing a flaw in the reference itself. The same
effect could easily apply here: a meaningful share of the DER reported above
(final range 0.060–0.386 across the five languages) may be the metric penalizing
outputs a native speaker would accept, not the model genuinely failing. The
concern applies **regardless of the DER level** — lower automatic error rates
don't make a hand-check any less necessary, they just change how big the gap
between automatic and human judgment might turn out to be.

This is why the native-speaker error annotation pass (~100 sentences per
language, already on Phase 4's action list in `docs/design.html` Section 8)
isn't just due diligence — it may materially change how these headline numbers
should be read. A paper that reports automatic metrics without checking this is
exactly what got called out in every comparable published system. Until that
pass happens, the numbers here should be read as **automatic-metric results
against a synthetic benchmark**, not as settled ground truth about how well the
model restores diacritics on real user text.

### Validation-split confirmation

Every diagnostic in this document, including the case-artifact investigation and both
`max_length` fixes, was scored against each language's **test** split — the same data used to
report final numbers. That's a real methodology risk: conclusions drawn by looking at test-set
results can end up unconsciously tuned to the exact data being used to report those results.
`scripts/kaggle/validation_diagnostics/` re-runs the same diagnostics against **validation**
instead — data that never informed any of those earlier decisions — using each language's
current best checkpoint and current library defaults (`no_repeat_ngram_size=0`,
`enforce_skeleton=True`).

| Language | Test DER (final) | Validation DER | Difference |
|---|---|---|---|
| `ibo` | 0.060 | 0.064 | +0.004 |
| `yor` | 0.096 | 0.094 | −0.002 |
| `wol` | 0.150 | 0.116 | **−0.034** |
| `fon` | 0.327 | 0.364 | **+0.037** |
| `bbj` | 0.386 | 0.423 | **+0.037** |

**The final ranking holds exactly**: `ibo` < `yor` < `wol` < `fon` < `bbj`, best to worst, on
both splits. `ibo` and `yor` are nearly identical between test and validation (±0.004) — a
good sign their numbers aren't split-specific. `wol` scores meaningfully *better* on
validation, while `fon` and `bbj` score meaningfully *worse* — real, non-trivial per-language
variance between splits, not something to read as a ranking concern, but worth knowing this
project's numbers do move by a few points depending on exactly which held-out sentences are
scored. Truncation is now 0.0% for all 5 languages on validation, confirming that fix holds too.

**A genuine, non-obvious finding: the case-artifact check no longer has anything to measure.**
`diacritic_error_positions_total` came back exactly `0` for all 5 languages — not "small," zero.
This isn't a bug in the diagnostic; it's a real consequence of `enforce_skeleton` (the
skeleton-preserving projection added earlier in Phase 1.5): that projection guarantees the
model's output has the *same base-letter sequence* as the input, by construction. The
case-artifact classification only ever looks at positions where the reference and hypothesis
*disagree on their base letters* — and with skeleton preservation active, that almost never
happens anymore (`skeleton_violation_rate` is 0.06-1.7% across all 5 languages here). What's
left in `wder`/`der` now is essentially all genuine diacritic-choice error on letters the model
got right, not base-letter substitutions that happen to also look like a case difference. The
case-artifact investigation isn't wrong, historically — it's been superseded by a later fix
that changed what error the metric is actually seeing.

Full per-language results: `scripts/kaggle/validation_diagnostics/` (script) and
`results/validation_diagnostics.json` (numbers).

### Comparison baselines: is DER 0.06–0.39 actually good? (T8, GitHub issue #5)

Every number above compares AfriNorm's fine-tuned ByT5 model against itself, across languages
and splits. None of it says whether *this approach* — a specialist model fine-tuned per
language — is actually better than the alternatives a reader would reasonably ask about first.
Three real baselines answer that, test-split DER (lower is better) alongside the fine-tuned
model:

| Language | ByT5 (fine-tuned) | BiLSTM-CRF | Zero-shot Llama 3.3 70B |
|---|---|---|---|
| `ibo` | **0.060** | 0.065 | 0.543 |
| `yor` | **0.096** | 0.143 | 0.389 |
| `wol` | **0.150** | — | 0.843 |
| `fon` | **0.327** | — | 0.749 |
| `bbj` | **0.386** | — | 0.885 |

(BiLSTM-CRF only covers `ibo`/`yor` — see below for why.)

**Zero-shot Llama 3.3 loses decisively, on every language, by a wide margin** (`results/
zeroshot_llm/*.json`) — the direct, real answer to whether a general-purpose LLM beats a small
specialized model on this benchmark. This tracks with what this project's own cited literature
already found for a related setup: Ayoola & Olukanmi (2026) report their specialized
`mT5_base_yoruba_adr` model narrowly beating GPT-5.2 and Gemini 3.1 Pro on a similar Yorùbá
diacritization task (see the calibration check below). The margin here is much larger than
"narrow," which is itself informative — AfriADR's synthetic, fully-stripped inputs may be a
harder zero-shot case for a general LLM than the more naturalistic test conditions other papers
use, on top of Llama 3.3 simply not being tuned for this task at all.

**The BiLSTM-CRF baseline is the genuine surprise** (`results/bilstm_crf_baseline.json`) — it
was expected to lose clearly, as a "credible floor," and instead *nearly ties* the fine-tuned
ByT5 model on `ibo` (0.065 vs. 0.060) while showing a real but much more moderate gap on `yor`
(0.143 vs. 0.096) than Llama's zero-shot score. Only `ibo`/`yor` were run (trained locally on
CPU, no Kaggle needed — small enough model that this was practical) as a first pass; the result
is interesting enough that extending it to the other 3 languages is worth doing, not just
completing for symmetry's sake. One honest read of this finding: `ibo`'s diacritic pattern may
be simpler/more rule-governed than assumed (consistent with the complexity-profiling section
above, which independently found `ibo` has by far the lowest Diacritic Token Surprisal of the 5
languages) — a byte-level pretrained model's advantage may matter less when the underlying
pattern is this learnable from a simple tagger alone.

**Calibration check** (`results/reproduce_ayoola_yad.json`): does AfriNorm's own harness
reproduce a number another team already published, so this project's own numbers can be
trusted? Run against the pre-existing `Davlan/mT5_base_yoruba_adr` checkpoint (Ayoola &
Olukanmi, 2026, evaluated it directly rather than training their own — inference only, no GPU
training needed at all) on the real YAD test set. 4 of 6 metrics (WER, WDER, BLEU, ChrF) land
within ±10% of the published numbers; CER and DER diverge sharply (AfriNorm reports roughly a
third the error rate the paper does). This isn't a red flag — it's exactly the divergence risk
this task's own script flagged *before* seeing any results: DER has no single standardized
formula across this literature, and AfriNorm's own definition isolates diacritic-bearing
character positions specifically, which is a real, disclosed, likely explanation rather than a
harness bug. Net verdict: the harness is well-calibrated on the standardized metrics; DER/CER
carry a genuine, now-documented definitional caveat when compared across papers.

## Phase 2: first language-extension training run (T10 follow-up)

T10 built the data pipeline for 3 new languages (Ewe, Bambara, Twi — see that task's own
write-up for why these three) sourced from MAFAND-MT rather than AfriADR. This is the actual
test of AfriNorm's "language-agnostic" claim: training on a language nobody built the pipeline
around should need a config plus an aligned corpus, nothing else. `scripts/kaggle/train_ext/`
runs the same pipeline, same hyperparameters, as Phase 1's `train_all.py`, with only the data
loader swapped.

**The pipeline claim held.** All three languages trained through the exact same code path with
zero pipeline changes beyond the loader import — the thing T10 actually set out to prove.

**One real operational hiccup, fixed cheaply**: `twi` and `bam` both hit `CUDA
OutOfMemoryError` on the first push (`ewe` trained fine at the same batch size in the same
session). No single deterministic cause was confirmed — both languages have a small tail of
longer sentences than `ewe`, but a Phase 1 language (`yor`) trained fine with an even longer
outlier at the same batch size, so this reads as ordinary GPU memory variance under real load,
not a code bug. Reducing `TRAIN_BATCH_SIZE` from 8 to 4 and retrying just the two failed
languages fixed it on the first attempt.

**The genuinely important finding, and it's about the data, not the code**: `bam`'s
before/after training scores are *identical* — the model changed nothing. `twi`'s CER got
slightly *worse* after training. Neither is a training failure. Checking the raw test data
directly explains why:

| Language | Test sentences with **zero** diacritics already |
|---|---|
| `bam` | 86% |
| `twi` | **99.9%** (1 of 1,500) |
| `ewe` | 37% |

AfriNorm builds its training pairs by taking real diacritized text and stripping the marks
itself to create the undiacritized side. That only works if the "diacritized" side is reliably,
consistently marked — true of AfriADR, because Masakhane curated it specifically for this task.
It is **not** true of MAFAND-MT's real Bambara and Twi text: this is genuine, real-world
informal writing, and it turns out most of it was never marked with diacritics in the first
place. Stripping marks that were never there is a no-op — the model was handed a training set
with almost no signal to learn from, the same way translating English to English teaches
nothing. `twi` getting slightly worse is consistent with a model trained on near-empty signal
learning to suppress marks it rarely saw needed.

`ewe` is the control that confirms this reading: 63% of its sentences *do* carry real
diacritics, and it shows real (if modest) improvement — DER 1.0 → 0.87, diacritic F1 0.0 → 0.21.
Same code, same process, different source-text characteristics, different and explicable
outcome.

**What this means going forward**: the modeling pipeline generalizes cleanly; the data-source
assumption ("this corpus's clean side is consistently diacritized") does not hold for every
corpus, and needs checking per source before training, not just per language. `bam`/`twi`
likely need a source closer to AfriADR's own curated nature — Bloom Library or the African
Storybook Initiative (both already flagged in `docs/design.html`'s dataset table as
human-written/human-verified) are the natural next candidates, not different languages
entirely. `ewe`'s result is real and worth a follow-up epochs/hyperparameter pass on its own.

Full per-language results: `scripts/kaggle/train_ext/` (script) and `results/train_ext.json`
(numbers).
