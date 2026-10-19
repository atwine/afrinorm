# `results/` — committed per-run training & rescoring artifacts

One JSON file per completed Kaggle training or rescoring run, so the project's
headline numbers are reproducible from the repo rather than only recoverable
from Kaggle kernel pages (which rotate and aren't guaranteed to persist).

Each file's schema matches the script that produced the run — see the
`scripts/kaggle/<run-name>/<...>.py` `results_path.write_text(json.dumps(...))`
call for the exact shape. Files transcribed from the narrative docs carry a
`_provenance` field naming the source section; the one file that is a real
kernel output artifact (`train_all_first_run_partial.json`) has no such field
because it is the ground truth, not a transcription.

## Files (chronological — read alongside PHASE1_TRAINING_RESULTS.md)

| File | Run | What it established |
|---|---|---|
| `train_all_first_run_partial.json` | `scripts/kaggle/train/` (first attempt) | bbj/fon/ibo completed; wol/yor failed with a disk-space bug. Real kernel output artifact (not transcribed). Numbers here are **historical** — suppressed by the byte-level `no_repeat_ngram_size=3` constraint (see below). |
| `rescore_case_artifact.json` | `scripts/kaggle/rescore/` | Case-inconsistency investigation on wol/yor: case-only differences are a minor factor (8.4% / 3.4% DER drop if case-folded), not the top driver. Historical (ngram=3) numbers. |
| `train_yor_fix.json` | `scripts/kaggle/train_yor_fix/` | yor retrained at `max_length=512` (up from 256): truncation 52.4% → 3.3%, DER 0.684 → 0.526. Historical — still ngram-suppressed. |
| `train_fon_fix.json` | `scripts/kaggle/train_fon_fix/` | fon retrained at `max_length=512`: barely moved (DER 0.77 → 0.744, still 50.1% truncated) — pointed away from length and toward the decoding constraint. Historical — still ngram-suppressed. |
| `rescore_no_ngram.json` | `scripts/kaggle/rescore_no_ngram/` | **The decisive fix.** wol/yor/fon rescored with `no_repeat_ngram_size=0` (inference only): DER 0.336/0.526/0.744 → **0.150/0.096/0.327**, truncation essentially eliminated, `skeleton_violation_rate` collapsed from ~90-97% to under 10%. |
| `train_ibo_bbj_fix.json` | `scripts/kaggle/train_ibo_bbj_fix/` | ibo/bbj retrained from scratch with corrected defaults (checkpoints were gone): ibo DER 0.74 → **0.060** (now the best language), bbj DER 0.77 → **0.391**. |
| `train_bbj_fix2.json` | `scripts/kaggle/train_bbj_fix2/` | bbj retrained again with NFC normalization: DER 0.391 → 0.386 — the normalization hypothesis did **not** hold up. First real use of diacritic precision/recall/F1. |
| `validation_diagnostics.json` | `scripts/kaggle/validation_diagnostics/` | Every diagnostic above was scored on test — this re-runs them on **validation** instead, confirming the final ranking holds exactly (with real per-language movement) and that the case-artifact check now reports zero classifiable positions on all 5 languages, superseded by skeleton-preserving projection making base-letter mismatches nearly nonexistent. Current-defaults numbers, not historical. |
| `bilstm_crf_baseline.json` | `src/afrinorm/baselines/bilstm_crf.py` (T8a, part of [issue #5](https://github.com/atwine/afrinorm/issues/5)) | Comparison baseline (character-tagging BiLSTM + CRF, not fine-tuned ByT5), `ibo`/`yor` only, trained locally on CPU (no Kaggle needed). Genuine finding: nearly ties ByT5 on `ibo` (0.065 vs 0.060 DER) — not the clear win the baseline was assumed to produce. |
| `reproduce_ayoola_yad.json` | `scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py` (T8c, part of [issue #5](https://github.com/atwine/afrinorm/issues/5)) | Calibration check: does the harness reproduce a published number? Inference-only against the pre-existing `Davlan/mT5_base_yoruba_adr` checkpoint (no training), run locally on CPU. 4/6 metrics (WER, WDER, BLEU, ChrF) land within ±10% of Ayoola & Olukanmi (2026)'s published numbers; CER/DER diverge sharply, matching this task's own pre-registered risk flag that DER has no single standardized formula across the literature — a metric-definition difference, not a harness bug. |
| `zeroshot_llm/*.json` | `scripts/zeroshot_llm/zeroshot_llm.py` (T8b, part of [issue #5](https://github.com/atwine/afrinorm/issues/5)) | Zero-shot LLM baseline, all 5 languages, Llama 3.3 70B (self-hosted, zero API cost) against AfriNorm's own full test splits. Loses decisively to the fine-tuned ByT5 model on every language (DER 0.39–0.89 vs. ByT5's 0.06–0.39) — the real, direct answer to whether a general-purpose LLM beats this project's specialized model on this benchmark. |
| `train_ext.json` | `scripts/kaggle/train_ext/` (T10 follow-up) | First real training run on the 3 language-extension languages (Ewe, Bambara, Twi), sourced from MAFAND-MT. Pipeline generalized with zero code changes. Genuine finding: `bam`/`twi`'s real MAFAND-MT text is 86%/99.9% already-undiacritized, leaving almost no training signal — a data-source limitation, not a pipeline bug. `ewe` (only 37% already-undiacritized) shows real, if modest, improvement (DER 1.0 → 0.87). |
| `train_ext_t14.json` | `scripts/train_ext_server.py` (T14, GPU server) | **T14 complete.** `ewe`-only re-run with CER-based checkpoint selection (T9's `metric_for_best_model` mechanism) and 10 epochs (up from 5, justified in the script's own docstring). Real, substantial improvement: DER **1.0 → 0.634** (37% relative reduction from the original T10 run), `cer_improved=True`. Sample predictions show genuine diacritic learning (e.g. `atɔ` → `atɔ̃` correctly restored) alongside remaining gaps (`démocratique`'s accents still missed) — real progress, not yet saturated. |
| `train_3seed.json` | `scripts/train_3seed_server.py` (T9, all 5 languages) | **T9 complete** — 3-seed reruns with `metric_for_best_model="cer"`, all 5 AfriADR languages, run directly on a GPU server (not Kaggle) after a real infrastructure move. Final DER ranking, best to worst: `ibo` **0.0596 ± 0.0015** < `wol` **0.0852 ± 0.0029** < `yor` **0.0938 ± 0.0010** < `fon` **0.330 ± 0.004** < `bbj` **0.389 ± 0.003** — tight cross-seed variance throughout. `bbj` closely reproduces its original Kaggle number (0.390), confirming that result was genuinely stable, not a fluke. `fon` is a first-ever clean 3-seed result for that language (its two prior Kaggle attempts both hit CUDA OOM). `wol` and `yor` have **swapped positions** relative to this project's earlier historical ranking (`wol` was 0.150, worse than `yor`'s 0.096 pre-T9 — now `wol` at 0.085 is notably better than `yor`'s 0.094), a genuine change under the corrected pipeline, not noise. Getting here required fixing 4 real bugs surfaced only at full training scale: `generation_max_length` was never set, so CER-based checkpoint selection was silently choosing checkpoints based on generations truncated to ~21 bytes; `fp16` was upgraded to `bf16` on hardware that supports it; a tokenizer decode path (`transformers==5.0.0`, upstream) rebuilt its full added-tokens dict on every call, making real-scale eval passes take 20+ minutes; and `compute_metrics` never sanitized `-100` cross-batch padding in *predictions* (only ever did so for labels), crashing every seed on the real eval set. |
| `reproduce_ayoola_yad_nfd.json` | `scripts/rescore_yad_nfd.py` (run plan #17, laptop CPU) | The calibration rerun reproduces `reproduce_ayoola_yad.json` exactly. Rescoring under NFD does not explain the CER gap to the published number (CER 0.111 NFC, 0.096 NFD, against 0.3485 published): the NFD hypothesis is ruled out. |
| `bilstm_crf_baseline_3seed.json` | `scripts/train_bilstm_crf_local.py` (run plan #18, #15, laptop CPU) | BiLSTM-CRF, seeds 42-44, all five languages. It beats ByT5 on `fon` in every seed; `ibo` and `bbj` vary widely across seeds. |
| `gpu/<job-id>/` | the GPU mailbox runner (`docs/GPU_RUNNER.md`), jobs 0003-0012 | One folder per GPU job: `result.json`, predictions, the server's status and log, the cloud watcher's report, and `PROVENANCE.json` (code commit, server and GPU, times, source mailbox commit, SHA-256 of every file). Jobs: 0003 Ewe 5 epochs (#19); 0004 seeds 45-46, all five languages (#23); 0006-0007 Ewe 10 epochs seeds 43-44; 0008 ByT5-base on `yor`; 0010-0012 joint multilingual model seeds 42-44 (#25). |
| `train_5seed.json` | `scripts/aggregate_seeds.py` | Seeds 42-44 (`train_3seed.json`) pooled with 45-46 (`gpu/0004-seeds-45-46`). All five seeds rank the languages identically. The Section 6 correlations and exact p-values are unchanged (DSS ρ 0.8, p 0.133). |
| `projection_on_off.json` | `scripts/projection_on_off.py` (run plan #21) | Scores with and without skeleton projection, seeds 45-46. Raw CER makes projection look harmful for `bbj` only because AfriADR's `bbj` references use 3,999 U+00A0 no-break spaces that the inputs lack. With whitespace collapsed, projection never makes a `bbj`, `fon` or `ibo` sentence worse. |
| `error_analysis.json` | `scripts/error_analysis.py` (run plan #20) | Word-level and mark-level errors, seeds 45-46. In `bbj` and `fon`, most errors fall on words with several spellings in training; the model mostly outputs the majority spelling. A third of their ambiguous words need another spelling, against 8% for `ibo` and `wol`. Mark errors are tone confusions. |
| `afriadr_diacritic_coverage.json` | `scripts/afriadr_diacritic_coverage.py` | Share of AfriADR sentences whose reference carries a mark, same rule as DER. Not every sentence does: training shares run from 94.9% (`ibo`) to 99.8% (`bbj`). Corrects the paper's earlier "every sentence by construction". |
| `afriadr_length_audit.json` | `scripts/afriadr_length_audit.py` | AfriADR sentences longer than the 512-token limit (511 bytes plus the end token), which are cut in training and decoding. Test references over the limit: 32 `fon`, 18 `yor`, 11 `wol`, none in `ibo` or `bbj`. The joint model's tag pushes two more `fon` inputs over (one train, one validation), not four as the draft first said. Also the input-versus-reference skeleton violation rate, which matches the models' residual SVR exactly (`wol` 0.018, `yor` 0.0026). |
| `length_cut_effect.json` | `scripts/length_cut_effect.py` | What the 511-byte cut costs. Marked letters beyond the cut always count as errors: 1.6% of the test set's marked letters for `wol`, 1.5% for `fon`, 0.5% for `yor`, none for `ibo` and `bbj`, so the cut raises DER by at most that much and cannot change the ranking. DER of seeds 45-46 scored only before the cut: `wol` 0.0886 -> 0.0741, `yor` 0.0959 -> 0.0921, `fon` 0.3304 -> 0.3215. |
| `joint_tag_leak.json` | `scripts/joint_tag_leak_check.py` | The joint model never wrote its language tag into an output: 0 of 22,701 test outputs (three seeds, raw and projected). |
| `extra_runs_summary.json` | `scripts/summarize_extra_runs.py` | The joint model against the separate models, seed by seed: joint DER lower in 14 of 15 pairs (mean -5.1%), same ranking. ByT5-base on `yor`: DER 0.0890 ± 0.0008 against 0.0946 ± 0.0014. Ewe at 10 epochs over three seeds: DER 0.645 ± 0.075. |

## Final ranking (best to worst DER) — 5-seed mean ± std, `train_5seed.json`

The authoritative numbers as of 2026-10-18 (seeds 42-46). The joint model
(`extra_runs_summary.json`) gives the same order.

| Language | Train | DER (5-seed mean ± std) |
|---|---|---|
| `ibo` | 6,998 | **0.0602 ± 0.0030** |
| `wol` | 3,360 | **0.0866 ± 0.0029** |
| `yor` | 6,644 | **0.0946 ± 0.0014** |
| `fon` | 2,637 | **0.330 ± 0.003** |
| `bbj` | 2,232 | **0.387 ± 0.008** |

The earlier 3-seed table (`train_3seed.json`, seeds 42-44): `ibo` 0.0596 ± 0.0015, `wol`
0.0852 ± 0.0029, `yor` 0.0938 ± 0.0010, `fon` 0.330 ± 0.004, `bbj` 0.389 ± 0.003.

## Earlier single-seed ranking (pre-T9, historical)

Kept for context — this is what a single training run per language produced, before T9 added
3-seed reruns and CER-based checkpoint selection. `wol` and `yor` have swapped positions
between this table and the one above; everything else holds the same relative order.

| Language | Train | DER (single-seed, historical) |
|---|---|---|
| `ibo` | 6,998 | 0.060 |
| `yor` | 6,644 | 0.096 |
| `wol` | 3,360 | 0.150 |
| `fon` | 2,637 | 0.327 |
| `bbj` | 2,232 | 0.386 |

For the narrative version — the investigation trail, the corrected hypotheses,
and the caveats — see [`../PHASE1_TRAINING_RESULTS.md`](../PHASE1_TRAINING_RESULTS.md).
The runs above are also described in [`../CHANGELOG.md`](../CHANGELOG.md) in
shipment order.
