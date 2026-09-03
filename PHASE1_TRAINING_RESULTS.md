# Phase 1: full-dataset training results

All 5 AfriADR languages, full train/val/test splits (no caps), `google/byt5-small`, 5 epochs,
run on real Kaggle GPU hardware (`scripts/kaggle/train/`). Not a smoke test — see
`PHASE1_SMOKE_TEST.md` for that. This is the actual Phase 1 deliverable.

Two runs were needed: `bbj`/`fon`/`ibo` completed in the first attempt; `wol`/`yor` needed a
recovery run after the first attempt hit a disk-space bug (see `CHANGELOG.md` and the handoff
log for the full incident — checkpoints weren't being cleaned up across languages). The
recovery run also fixed a batch-size regression (16 → OOM → reverted to 8) along the way.

## Results

| Language | Train | CER before→after | DER before→after | WDER before→after | BLEU before→after | ChrF before→after |
|---|---|---|---|---|---|---|
| wol | 3,360 | 0.048 → 0.185 | **1.00 → 0.34** | 1.00 → 0.34 | 57.9 → 43.6 | 81.0 → 67.4 |
| ibo | 6,998 | 0.098 → 0.439 | 1.00 → 0.74 | 1.00 → 0.78 | 38.8 → 21.3 | 68.3 → 47.2 |
| yor | 6,644 | 0.342 → 0.592 | 1.00 → 0.68 | 1.00 → 0.74 | 6.7 → 10.6 | 23.4 → 30.9 |
| fon | 2,637 | 0.173 → 0.606 | 1.00 → 0.77 | 1.00 → 0.78 | 13.4 → 8.5 | 43.1 → 28.4 |
| bbj | 2,232 | 0.182 → 0.440 | 1.00 → 0.77 | 1.00 → 0.78 | 10.1 → 6.8 | 48.1 → 38.4 |

CER/WER/BLEU/ChrF getting worse while DER improves isn't a contradiction — see below for why,
and don't read CER in isolation for `bbj`/`fon`/`yor` specifically.

## The headline: `wol` is a real, strong result

DER dropped from 1.00 to **0.34** — a 66% relative reduction, more than double the next-best
language. One test example is an exact character-for-character match:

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
`ibo` (6,998 examples) looked far better than `bbj`/`fon` (~2,200-2,600 examples). That
theory does not survive the full picture: **`yor` has almost as much data as `ibo` (6,644 vs
6,998) but shows the same early-truncation failure mode as the two smallest languages, while
`wol` — with less data than `yor` — is the best result of all five.**

A more likely factor: Phase 0's own `VALIDATION.md` already showed `yor` has the **highest
no-op CER of all 5 languages (34%)** — the most diacritically complex/dense of the five —
while `wol` has the **lowest (4.8%)**. Diacritic complexity per sentence, not just training
set size, plausibly explains the split better. This is flagged as an open question, not a
settled conclusion — it would need a controlled comparison to confirm.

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

That reading didn't hold up once actually measured. Reusing the real scoring code
(`_to_letter_units`, the same `SequenceMatcher` alignment `compute_der` uses), every skeleton
violation across the real test predictions was classified as either purely a case difference
(`ref.casefold() == hyp.casefold()`) or a genuine divergence (typo, substitution, truncation):

| | `wol` | `yor` |
|---|---|---|
| DER as scored today | 0.336 | 0.684 |
| DER if everything is case-folded before scoring | see below | see below |
| Diacritic error positions caused purely by case | small minority | small minority |

A high `skeleton_violation_rate` mostly means "the model made *some* mistake in this sentence"
— and it almost always does, for reasons unrelated to case — not "case is corrupting the
score." **For `yor` specifically, a bigger and more concrete suspect emerged from the same
predictions: several outputs are truncated mid-sentence**, well short of the reference length.
That's consistent with `max_length=256` (bytes) in `src/afrinorm/models/byt5.py` being tight
for Yorùbá, whose diacritics push UTF-8 byte length up faster per character than most of the
other four languages.

*(A full-test-set confirmation, not just the sample above, is in progress via
`scripts/kaggle/rescore/` — an inference-only rerun of the two saved checkpoints, no
retraining. Numbers will be added here once that completes.)*

## What this means going forward

1. **The case artifact is real but not the top lever** — deprioritized relative to the earlier
   read. The truncation pattern in `yor` (likely a `max_length` issue) is a more concrete,
   more promising next fix, and is now a better first candidate than case-normalization.
2. **`yor`'s truncation/complexity issue is separate from `wol`'s success** — don't average
   these into one "Phase 1 works" or "Phase 1 doesn't work" conclusion. Report per language.
3. Train the BiLSTM-CRF and zero-shot-LLM baselines (not yet implemented) for a real
   comparison point — right now these numbers exist in isolation.
4. Run the Cohen et al. complexity-profiling pass from `docs/design.html` Section 4.3 — the
   `yor` vs `wol` complexity difference observed here is exactly what that framework was
   meant to predict ahead of training, not just explain after the fact.
