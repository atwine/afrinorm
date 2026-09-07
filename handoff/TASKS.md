# Task board

Local, offline coordination between multiple agents (Claude, Devin, Codex) working on this
repo without all of them needing GitHub access. See `AGENT_PROTOCOL.md` in this same folder
for exactly what an assigned agent should do. See `../HANDOFF.md` for the narrative session
log — this file is the structured status board, that one is the story.

**How this works:** tasks are pre-assigned by the user, not self-claimed — no race condition
to worry about. Each assigned task gets its own git worktree (a real local checkout on its own
branch, sibling folder `../afrinorm-worktrees/<worktree-name>/`, not inside this repo). The
assigned agent works there, commits there, and marks itself `done` in the table below when
finished. Claude periodically checks this table and the branches for `done` rows, reviews the
work in place, fixes what it can, and merges into `development` locally — no GitHub push
required for any of this. GitHub only re-enters the picture when the user wants a checkpoint
published (`git push origin development`) or when work is ready to move toward `staging`/`main`.

Status values: `unassigned` · `assigned` · `in progress` · `done` (agent finished, awaiting
Claude's review) · `in review` (Claude is reviewing/fixing) · `merged` (landed on local
`development`) · `blocked` (needs the user's input) · `superseded` (a parallel/duplicate
attempt at the same task was merged instead -- branch kept in git history, not deleted).

---

## Tier 1 — simple, no GPU/Kaggle/API needed, good first tasks

| ID | Task | Difficulty | Assigned to | Worktree / branch | Status | Report | Task brief |
|---|---|---|---|---|---|---|---|
| T1 | Add missing citation (Chen et al. 2024) to the complexity-profiling section | trivial | Devin | `../afrinorm-worktrees/devin-t1-missing-citation` on branch `agent/devin/t1-missing-citation` | merged | Chen et al. (2024) added to Section 9 next to Cohen et al. (2026) via its canonical ACL Anthology link. Claude verified the citation is real and accurate (fetched the paper directly), ruff/HTML-balance clean, merged into local `development`. | [tasks/t1-missing-citation.md](tasks/t1-missing-citation.md) |
| T2 | Soften the "beats GPT-5.2/Gemini" claim; cite the counter-finding (Toyin et al. 2025) | trivial | Codex | `../afrinorm-worktrees/codex-t2-llm-claim-nuance` on branch `agent/codex/t2-llm-claim-nuance` | merged | Both citations (Ayoola & Olukanmi 2026, Toyin/Magdy/Aldarmaki 2026) verified real and accurate by Claude. The work itself was complete; only the env-check step was genuinely blocked (no `.venv` in the worktree) — see `AGENT_PROTOCOL.md`, now fixed. Auto-merged cleanly alongside T1. | [tasks/t2-llm-claim-nuance.md](tasks/t2-llm-claim-nuance.md) |
| T3 | Reproducibility artifacts: committed `results/` directory + pinned `requirements-kaggle.txt` | simple | Devin | `../afrinorm-worktrees/devin-t3-reproducibility-artifacts` on branch `agent/devin/t3-reproducibility-artifacts` | merged | Claude verified `train_all_first_run_partial.json` is byte-identical to the real kernel artifact (not a transcription, as claimed), spot-checked transcribed numbers against `PHASE1_TRAINING_RESULTS.md`/`CHANGELOG.md` (match), confirmed the `requirements-kaggle.txt` caveat is honest, not overclaimed. Auto-merged cleanly, ruff clean. | [tasks/t3-reproducibility-artifacts.md](tasks/t3-reproducibility-artifacts.md) |
| T4 | Implement skeleton-preserving projection at inference (reuse existing alignment code) | medium | Codex | (merged, worktree removed) | merged | Claude hand-verified the alignment logic against all 4 test scenarios, confirmed 69/69 tests pass and ruff clean post-merge. Minor unfixed note: `_letter_units()` duplicates `_to_letter_units()` from `afrinorm.eval.metrics` rather than reusing it as suggested — working, not blocking. | [tasks/t4-skeleton-projection.md](tasks/t4-skeleton-projection.md) |
| T5 | Implement the `afrinorm restore` CLI command (currently a stub) | medium | Codex | (merged, worktree removed) | merged | Claude verified: clear `--lang` validation, explicit stderr warning when no `--checkpoint` given, 3/3 tests pass with a sensible mocking approach, ruff clean. Auto-merged cleanly alongside T4. Known real gap (not fixable here): no locally trained checkpoint exists to manually verify real output quality. | [tasks/t5-cli-restore.md](tasks/t5-cli-restore.md) |

## Tier 2 — needs judgment calls or touches shared analysis code, still no GPU

| ID | Task | Difficulty | Assigned to | Worktree / branch | Status | Report | Task brief |
|---|---|---|---|---|---|---|---|
| T6 | Add the automatic-metric-strictness caveat prominently to the write-up (AfriADR inputs are synthetic; a real user's text differs) | simple-medium | Devin | (merged, worktree removed) | merged | Claude independently fetched the real Náplava et al. (2021) PDF and confirmed Devin's specific 19%/25% error breakdown is exact, sourced directly from the paper's own table — not a plausible-sounding fabrication. Clean, honest caveat; 72/72 tests pass, ruff clean. | [tasks/t6-metric-strictness-caveat.md](tasks/t6-metric-strictness-caveat.md) |

## Tier 3 — needs Kaggle GPU and/or an LLM API

The local workflow proved itself across T1-T6 (all merged, real issues caught and fixed each
round). Tier 3 tasks now follow a different split — **see [`TIER3_PROTOCOL.md`](TIER3_PROTOCOL.md)
before assigning or working any of these**: the assigned agent writes/updates the Kaggle
script inside its own worktree but never runs it; Claude reviews it, then handles the actual
`kaggle kernels push`/monitoring/pull, since that's a real external action spending shared,
finite GPU quota, and this project has already made (and documented) real mistakes there.

| ID | Task | Difficulty | Assigned to | Worktree / branch | Status | Report | Notes |
|---|---|---|---|---|---|---|---|
| T7 | Redo `max_length`/truncation/case-artifact diagnostics on the **validation** split, not test | hard (Kaggle) | Devin (script) + Claude (Kaggle run) | (done, see `results/validation_diagnostics.json`) | merged | Ran on Kaggle: final ranking confirmed exactly on validation (`ibo`<`yor`<`wol`<`fon`<`bbj`), real per-language split variance (`wol` better, `fon`/`bbj` worse than test). Genuine finding: case-artifact check now reports zero classifiable positions on all 5 languages -- superseded by `enforce_skeleton` (T4), not a bug. Written up in `PHASE1_TRAINING_RESULTS.md` and `docs/design.html`. First successful Tier 3 task end-to-end. | [tasks/t7-validation-split-diagnostics.md](tasks/t7-validation-split-diagnostics.md) |
| T8a | Train a BiLSTM-CRF baseline (`ibo`/`yor` first) -- part 1 of [issue #5](https://github.com/atwine/afrinorm/issues/5) | hard (local CPU tried first, Kaggle fallback) | Codex | (merged, worktree removed) | merged | Trained locally on CPU (no Kaggle needed), ~71min/~61min per language. Real result: `ibo` DER 0.0649 (ByT5: 0.060, nearly tied -- genuine surprise), `yor` DER 0.1429 (ByT5: 0.096, real but moderate gap). 91/91 tests pass (including the previously-skipped torchcrf test, now that the optional dependency is installed), ruff clean. See `results/bilstm_crf_baseline.json`. | [tasks/t8a-bilstm-crf-baseline.md](tasks/t8a-bilstm-crf-baseline.md) |
| T8b | Zero-shot LLM baseline via OpenRouter -- part 2 of [issue #5](https://github.com/atwine/afrinorm/issues/5) | medium (API key held by Claude) | Devin | `../afrinorm-worktrees/devin-t8b-zeroshot-llm-baseline` on branch `agent/devin/t8b-zeroshot-llm-baseline` | in review | Devin's script (14 tests, ruff clean) reviewed; Claude added `--base-url` support for a self-hosted OpenAI-compatible endpoint (the user's local Llama 3.3 vLLM server, zero cost) and incremental per-sentence checkpointing after an early paid run (GPT-5.2, Gemini) lost in-progress results when stopped mid-language -- 23 new tests, 105/105 total, ruff clean. Running: Llama 3.3 full test split, all 5 languages (free, in progress). GPT-5.2/Gemini paid runs were stopped by the user to conserve OpenRouter credit; `yor` completed for Llama 3.3 (DER 0.389) before the checkpoint fix landed, remaining 4 languages in progress. | [tasks/t8b-zeroshot-llm-baseline.md](tasks/t8b-zeroshot-llm-baseline.md) |
| T8c | Reproduce Ayoola et al.'s published YAD number with our harness -- part 3 of [issue #5](https://github.com/atwine/afrinorm/issues/5) | hard (Kaggle + literature accuracy) | Codex | (superseded, worktree removed -- branch `agent/codex/t8c-reproduce-ayoola-yad` kept in git history) | superseded | **Superseded by T8c-devin, not merged.** After two rounds of Claude review/fixes, this branch was discovered to be verified against the *wrong paper* -- there are two different papers both involving "YAD" (Olawole/Alabi/Sakpere/Adelani's arXiv:2412.20218, a training paper, vs. Ayoola & Olukanmi's Applied Sciences 16(12):6195, the actual target -- a survey of 4 pre-existing models). This branch trained a fresh mT5-base from scratch and compared against the wrong paper's numbers; Devin's parallel attempt (T8c-devin) correctly identified that no training is needed at all (mT5_base_yoruba_adr is a pre-existing checkpoint) and got the real published numbers right on the first attempt. See T8c-devin's row and `handoff/tasks/t8c-reproduce-ayoola-yad.md` for the full story. | [tasks/t8c-reproduce-ayoola-yad.md](tasks/t8c-reproduce-ayoola-yad.md) |
| T8c-devin | Same task as T8c, assigned independently to Devin for an agent-comparison test | hard (Kaggle + literature accuracy) | Devin | `../afrinorm-worktrees/devin-t8c-reproduce-ayoola-yad` on branch `agent/devin/t8c-reproduce-ayoola-yad` | done | Script ready for Claude to run on Kaggle. Blind run independently caught both issues Codex needed a correction round for, before writing any code: (1) real dataset is `ajesujoba/YAD`, not `Niger-Volta-LTI/yoruba-adr` (verified via both repos' actual contents -- the latter is the unrelated 2018 project behind the paper's separate "Volta Baseline" row); (2) found and fixed a deeper issue the brief itself didn't anticipate -- Ayoola et al. didn't train their own mT5, "mT5_base_yoruba_adr" is the pre-existing public `Davlan/mT5_base_yoruba_adr` checkpoint (confirmed via its HF model card citing older, unrelated papers), so the script does inference-only calibration (no training) against real published numbers (CER 34.85%/WER 18.34%/DER 43.37%/WDER 18.33%/BLEU 0.6872/ChrF 0.8436, verified via the paper's own abstract across two independent sources) with an explicit 0-1→0-100 BLEU/ChrF scale conversion and disclosed DER-definition/tokenizer risk. `src/afrinorm/data/yad.py` loader + tests use real JSONL lines copied from the live repo. ruff clean, pytest 104 passed (17 new). Could not access the paper's full methodology text (MDPI 403s all automated fetches) -- relied on the peer-reviewed abstract, disclosed explicitly rather than guessed. | [tasks/t8c-reproduce-ayoola-yad-devin.md](tasks/t8c-reproduce-ayoola-yad-devin.md) |
| T9 | Re-run all 5 languages with 3 seeds each, report mean ± std; switch `metric_for_best_model` to DER/CER | hard (Kaggle, heavy) | Devin | `../afrinorm-worktrees/devin-t9-three-seed-reruns` on branch `agent/devin/t9-three-seed-reruns` | assigned | | [tasks/t9-three-seed-reruns.md](tasks/t9-three-seed-reruns.md) — 15 training runs total, ~17-18 GPU-hours estimated (see brief), likely needs multiple Kaggle pushes. |
| T10 | Phase 2: data pipeline for Ewe, Bambara, Twi (no GPU -- training is separate future work) | medium | Codex | `../afrinorm-worktrees/codex-t10-language-extension-data-pipeline` on branch `agent/codex/t10-language-extension-data-pipeline` | assigned | | [tasks/t10-language-extension-data-pipeline.md](tasks/t10-language-extension-data-pipeline.md) — real per-language sizes verified (Twi 6,121 / Bambara 6,013 / Ewe 5,003 total sentences), all within AfriADR's existing size range. |
| T11 | Phase 3: HuggingFace model/dataset cards, FastAPI demo endpoint | medium-hard | — | — | unassigned | | Partly code-only, but needs trained checkpoints to attach real numbers. |

---

## How to update this table

Whoever is working a task edits only their own row — change `Status`, `Assigned to`, and
`Worktree / branch` as it changes. Commit that single change to the row with a short message
like `TASKS: mark T4 in progress (devin)`. This file lives in the main repo (not in any
worktree), so every agent sees the same table by just reading this path.
