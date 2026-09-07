# T8c (parallel comparison run, assigned to Devin) — Reproduce Ayoola et al.'s published YAD number with our harness

**This is the same task as [`t8c-reproduce-ayoola-yad.md`](t8c-reproduce-ayoola-yad.md), assigned
independently to Codex in a separate worktree.** The user wants to compare how the two agents
handle the identical brief, so this file is intentionally the original, unmodified task — work
it fresh, don't look at Codex's worktree/branch or its output.

---

**Difficulty:** hard (Kaggle training + literature accuracy). **Follows the Tier 3 split —
read [`../TIER3_PROTOCOL.md`](../TIER3_PROTOCOL.md) before starting.** You write and prepare
the Kaggle kernel script; Claude reviews it, runs it, and reports the real numbers back.
**Files touched:** `scripts/kaggle/reproduce_ayoola_yad/` (new), possibly a small new loader in
`src/afrinorm/data/`, plus tests.

## Background

See [GitHub issue #5](https://github.com/atwine/afrinorm/issues/5), item 3. This is different
in kind from T8a/T8b — it isn't a new result, it's a **calibration check**: if AfriNorm's
harness can't reproduce a number another team already published, that's a reason to distrust
*all* of this project's own numbers, not just this one. `docs/design.html`'s Phase 0 section
says this explicitly: "validate [the harness] by reproducing a published number... within a
small tolerance before writing a single new line of training code" — that validation was
deferred, and this closes the loop.

**Target paper**: Ayoola et al., 2026 — *Automatic Diacritization Models for Yorùbá*
(published MDPI: https://www.mdpi.com/2076-3417/16/12/6195). AfriNorm's own docs already cite
this paper's `mT5_base_yoruba_adr` result on the **YAD** dataset (Niger-Volta-LTI Yorùbá ADR,
derived from MENYO-20k — see the dataset table in `docs/design.html` Section 5, and the repo at
https://github.com/Niger-Volta-LTI/yoruba-adr).

## What to do

1. **Get the real published number first — don't guess it.** Fetch the actual paper (the MDPI
   link above) and find the exact reported score for `mT5_base` on YAD: which metric (DER? CER?
   WER?), which split, and the exact value. AfriNorm has a documented habit of citing numbers
   precisely, not from memory (see how T6 verified Náplava et al.'s 19%/25% breakdown against
   the paper's actual table) — do the same here. If the paper reports a metric AfriNorm's
   harness doesn't compute exactly the same way (e.g. a different DER definition), note the
   discrepancy explicitly in your report rather than silently picking whichever value looks
   closest.
2. **Get the YAD data and match the paper's setup.** Clone/download
   https://github.com/Niger-Volta-LTI/yoruba-adr, and read its README for exact train/test
   split sizes and format. Write a small loader (`src/afrinorm/data/yad.py` or similar,
   following the shape of `afrinorm.data.afriadr`'s `AfriADRExample`/`load_split` pattern — this
   project has a convention of one small loader module per dataset, don't build a new pattern)
   that produces the same `(text, target)` pairs AfriNorm's training/eval code already expects.
   Match the paper's exact train/test split as closely as the public repo allows — if it isn't
   fully reproducible from what's public (e.g. a specific random seed for a split that wasn't
   released), say so plainly in your report; don't quietly substitute a different split without
   flagging it.
3. **Training script**: a new `scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py`,
   closely following `scripts/kaggle/train/train_all.py`'s structure but swapping in:
   - `google/mt5-base` as the model (not ByT5 — the point is to reproduce *their* model choice,
     not substitute ours), matching whatever hyperparameters the paper reports (epochs, learning
     rate, batch size) as closely as possible. Where the paper is silent on a hyperparameter,
     use a reasonable default and say so explicitly in a comment.
   - The YAD data loader from step 2, instead of `afrinorm.data.afriadr`.
   - Reuse `afrinorm.models.byt5.cleanup_intermediate_checkpoints` for checkpoint cleanup (it's
     model-agnostic, works the same for mT5) rather than reimplementing it.
   - Pin `"machine_shape": "NvidiaTeslaT4"` and `"dataset_sources": ["atwine/afrinorm-code"]` in
     `kernel-metadata.json`, same as every other Kaggle script.
4. **Eval and comparison**: score with `afrinorm.eval.metrics.evaluate_all` on YAD's test split,
   and write both AfriNorm's number and the paper's published number side by side in the output
   JSON, with the difference and whether it falls within a stated tolerance (propose one, e.g.
   ±10% relative, and justify why that's a reasonable bar for "the harness is calibrated
   correctly" rather than picking an arbitrary number).
5. **Output**: write to `/kaggle/working/reproduce_ayoola_yad_results.json`, following the
   `results/*.json` shape convention (see `results/README.md`).

## Local tests (no Kaggle needed)

- The YAD loader: if the repo's raw format is inspectable without downloading the full dataset
  (e.g. a small sample file), test parsing against a hand-written fixture matching that format.
- The tolerance-comparison logic (is-within-tolerance check) — a pure function, testable with
  hand-computed values regardless of any real training result.

## Done means (for your part)

- The real Ayoola et al. `mT5_base_yoruba_adr` number is correctly cited in your script's
  comments/report, with the exact metric and split named — verified against the actual paper,
  not recalled from AfriNorm's existing docs (which only summarize it).
- `src/afrinorm/data/yad.py` (or equivalent) follows the existing per-dataset loader
  convention and has tests.
- `scripts/kaggle/reproduce_ayoola_yad/` exists, follows `TIER3_PROTOCOL.md`'s checklist, and
  you have **not** run `kaggle kernels push`.
- Your report states plainly whether the public YAD repo fully supports reproducing the paper's
  exact split, and if not, exactly what had to be approximated.
