# START HERE: AfriNorm session handoff

Snapshot taken 2026-10-15 by Claude (Claude Code). Read this file first in any new session. It
tells you what the project is, where it stands, what is open, and the rules for working here.
The full history lives in `handoff/HANDOFF.md` (31 entries, newest at the top); you do not need
to read all of it to start.

Everything in this file was checked against the repository on the snapshot date, not recalled.
If something here disagrees with the repository, trust the repository and fix this file.

---

## 1. What the project is

AfriNorm is an open-source toolkit that restores missing diacritics (tone marks, underdots,
accents) in African-language text. It fine-tunes `google/byt5-small`, a byte-level
sequence-to-sequence model, once per language. A new language is added with a YAML file in
`configs/languages/` plus a data loader that exposes `load_split(language, split)`; the training
and evaluation code does not change. The evaluation harness (`src/afrinorm/eval/metrics.py`)
reports CER, WER, DER, WDER, BLEU, ChrF, and diacritic precision/recall/F1.

Repository: `github.com/atwine/afrinorm` (private). Local path:
`C:\Users\ic\OneDrive\Desktop\AfriNorm`.

## 2. The objective right now

Get **one** paper (`PAPER_DRAFT.md`) ready for journal submission. The user decided on a single
paper for this project; do not propose splitting it. The target journal is not chosen yet
(issue #27). A reviewer-style audit on 2026-09-15 scored the draft 68/100 against a journal
bar. The writing fixes since then are estimated to bring it to about 85; the remaining
experiments (P1/P2 below) are what close the gap.

Headline results already in the paper (3 seeds each, `results/train_3seed.json`):

| Language | Final DER (mean ± std) |
|---|---|
| Igbo (`ibo`) | 0.0596 ± 0.0015 |
| Wolof (`wol`) | 0.0852 ± 0.0029 |
| Yorùbá (`yor`) | 0.0938 ± 0.0010 |
| Fon (`fon`) | 0.330 ± 0.004 |
| Ghomálá' (`bbj`) | 0.389 ± 0.003 |

Ewe (extension language, single seed): DER 1.0 to 0.634 (`results/train_ext_t14.json`).
Bambara and Twi did not extend because their MAFAND-MT text is 86% and 99.9% undiacritized.

## 3. State of the repository at this snapshot

- **Branch:** `development` is the working branch for all paper work. Local and `origin` were
  in sync before this snapshot's commits.
- **Promotion gap:** `development` is about 26 commits ahead of `main` and 34 ahead of
  `staging`. All paper and handoff work since 2026-09-15 exists only on `development`.
  `main` and `staging` hold the T9/T14 code merged on 2026-09-15 (PR #13).
- **Checks:** `pytest` passes (168 tests, about 85 s on CPU). `ruff check .` is clean (one
  import-order fix was committed at this snapshot).
- **Other worktree:** `../afrinorm-worktrees/codex-t11-bam-twi-better-data-source` on branch
  `agent/codex/t11-bam-twi-better-data-source`. This is task T13 (a better Bambara/Twi data
  source), parked on purpose because the Bamádába source has no explicit reuse licence. Do not
  delete it or merge it without the user.
- **Security scanners are set up (2026-10-15), but nothing has been pushed.** gitleaks runs on
  every commit; gitleaks, pip-audit and Semgrep run in CI on every push. The user asked for no
  push yet, so `development` is several commits ahead of `origin`; ask before pushing. First
  results and open decisions: `handoff/SECURITY_SCANS_2026-10-15.md`. Two things to know
  before the first push: the CI `python-deps` job will fail as configured (see that file,
  "Waiting on the user", item 2), and commits in the parked T13 worktree are now refused by the
  shared pre-commit hook until its branch picks up `.pre-commit-config.yaml`.

## 4. Where things live

| File | What it is | Authority |
|---|---|---|
| `PAPER_DRAFT.md` | The paper: title, abstract, sections 1 to 9, references, appendices A to D, 5 figure placeholders | **The source of truth for the paper** |
| `handoff/PAPER_REVISION_PLAN.md` | Prioritised revision items P0 to P3, each linked to a GitHub issue | Current plan |
| `handoff/WRITING_REVIEW_2026-10-01.md` | 14 findings from an independent writing review, plus 3 questions for the user | Not yet triaged (see section 6) |
| `handoff/SECURITY_SCANS_2026-10-15.md` | What the security scanners check, their first results, and 3 decisions for the user | Security baseline |
| `handoff/HANDOFF.md` | Session-by-session log, newest entry first | History |
| `handoff/TASKS.md` | Task board for Devin/Codex hand-offs (T1 to T15) | Task status |
| `handoff/AGENT_PROTOCOL.md`, `handoff/TIER3_PROTOCOL.md` | Text to paste into Devin/Codex when handing them a task | Multi-agent rules |
| `PAPER_OUTLINE.md` | The original outline | **Historical.** It still describes the complexity analysis as a pre-registered prediction, which is not what happened. Do not copy claims from it into the paper |
| `results/*.json` | Every number in the paper. Section 9.1 of the draft maps tables to files | Source for any number |
| `COMPLEXITY_PROFILE.md` | Complexity metrics behind Table 5 | Source for Section 6 |
| `docs/DEVELOPMENT.md` | Repo layout, running tests, where training runs (GPU server, Kaggle), branching | Setup reference |

## 5. Open work: the GitHub issue tracker

All open as of this snapshot. Issue numbers match `PAPER_REVISION_PLAN.md`.

**No GPU needed**

| Issue | Item | Notes |
|---|---|---|
| #17 | P1.2: test whether NFD vs NFC counting explains the 3x CER/DER gap in Table 4 | Rescore saved predictions, or about 90 min CPU rerun |
| #18 | P1.6: BiLSTM-CRF with 3 matched seeds on `ibo`/`yor` | About 6.5 h CPU, can run overnight |
| #20 | P2.1: per-diacritic-mark error analysis for `bbj`/`fon`, new Section 5.5 | May need predictions regenerated |
| #21 | P2.2 remainder: skeleton-projection on/off ablation, all 5 languages | Rescoring only |
| #22 | P2.4: generate the 5 figures from the placeholders in `PAPER_DRAFT.md` | Figure 4 best after #18 |
| #16 | P0.2: strip drafting scaffolding (header, verification note, placeholder authors) | Do last, at submission |

**Needs GPU time** (server `kla-ac-gpu-02`, 2x A100 80GB; see `docs/DEVELOPMENT.md`)

| Issue | Item | Estimate |
|---|---|---|
| #19 | P1.8: one Ewe run, CER selection at 5 epochs, to separate selection from epoch budget | About 20 min |
| #23 | P3.1: seeds 45 and 46 for all 5 languages | About 4 GPU-hours |
| #24 | P3.2: 3-shot LLM condition | About 1 GPU-day |
| #25 | P3.3: one joint multilingual model (the paper's strongest thesis test; optional) | 3 to 4 GPU-hours per seed |

**Waiting on a user decision**

| Issue | Item |
|---|---|
| #27 | Choose the target journal (shortlist: Language Resources and Evaluation, ACM TALLIP, Computer Speech & Language, Natural Language Processing Journal; optional companion JOSS paper) |
| #26 | When to make the repo public, publish HuggingFace checkpoints, and finalise `CITATION.cff` |

**Older open issues** (lower priority, filed before the revision plan): #12 pre-registered
complexity prediction for a new language; #14 final repo polish (logo, README, onboarding);
#15 BiLSTM-CRF on `bbj`/`fon`/`wol`.

## 6. Found at this snapshot and not yet in the tracker

`handoff/WRITING_REVIEW_2026-10-01.md` was sitting untracked in the repo. It came from two tests
of a paper-writing skill that used this repo as a test bed. It lists 14 items; none has a
GitHub issue yet and none has been applied to the paper. Committed at this snapshot so it is no
longer at risk of being lost.

One of its findings was re-checked and is **confirmed**:

- **Bambara DER is misreported.** `PAPER_DRAFT.md` lines 493 to 494 say DER "remained at or
  near 1.0" for Bambara and Twi. `results/train_ext.json` records Bambara DER as **0.0** before
  and after training; Twi is 1.0. The sentence is wrong.
- **Extra wrinkle the review did not raise:** a DER of exactly 0.0 is surprising when 14% of
  Bambara test sentences do carry diacritics. Find out why (for example, whether Bambara's
  marked letters are combining marks the harness counts, or precomposed letters like `ɛ`/`ɔ`
  it does not) before rewriting the sentence, so the fix states the real reason. A lead: the
  `strip_diacritics` docstring in `src/afrinorm/data/mafand_mt.py` says letters such as `ɛ`,
  `ɔ`, `ɲ` and `ŋ` are treated as base letters and kept, so they never count toward DER.

The other 13 items are unverified claims or reference-list gaps (for example, "the majority of
African-language digital text" has no source, several BibTeX entries use "and others", Malema
still lacks page numbers, Imam et al. (2025) is in the outline but not the draft). The review
also asks the user three questions: keep or soften "most African-language digital text"; keep
"to our knowledge" or run a literature search first; and how the abstract should describe code
availability while the repo is private.

## 7. Suggested first moves (confirm with the user before starting)

The user decides the order. A reasonable proposal to put to them:

1. Get the user's answers on journal choice (#27) and the three review questions in section 6.
2. Fix the confirmed Bambara error, after finding out why its DER is exactly 0.0.
3. Triage the other 13 review items: file issues for real ones, apply small factual fixes.
4. Run the cheap experiments: #17 and #18 (CPU), #19 (about 20 min GPU).
5. Generate the figures (#22).
6. Before the first push: settle the security decisions in
   `handoff/SECURITY_SCANS_2026-10-15.md` (pin upgrades, the CI `python-deps` job), then ask
   the user before pushing.

## 8. Rules for working in this repo

These come from the user's global instructions and from decisions made in past sessions.

**Decisions and pushing**
- Any step with more than one reasonable answer is the user's call. Show the options and wait.
  This overrides any skill that says to proceed on reversible work.
- Ask before every push, including to `development`. Say what is about to be pushed.
- Promotion path: `development` to `staging` to `main`. `main` only through a pull request,
  and merging needs the user's explicit yes. Before code moves to `staging`: run the
  `code-review` skill and `/security-review`. Before a production PR: the
  `open-code-review-delegate` skill, and `unslop` over the PR title, body and commit messages.
- At the end of a session, add an entry at the top of `handoff/HANDOFF.md` (date, agent,
  branch, what changed, what is next) and update this file if the state above changed. The
  user alternates between Claude, Devin and Codex depending on credits, so the log is how the
  next agent picks up.

**Writing the paper** (the user's standing instructions for `PAPER_DRAFT.md`)
- Publication standard. Concise, precise, short sentences.
- Prose only. No bulleted lists inside the paper.
- Logical flow: nothing may be referenced that is not introduced, and no section may point to
  content that does not exist.
- Every number comes from a file in `results/`. Check it there; never recall it.
- Never invent a citation. If a reference cannot be verified, flag it rather than guess. Use the
  Consensus connector for literature checks (the user's rule for research work). Note:
  `cscjournals.org` blocks automated fetches, which is why the Malema entry has no pages.

**Multi-agent work**
- Devin and Codex work in their own worktrees under `../afrinorm-worktrees/`, never push, and
  only edit their own row in `handoff/TASKS.md`. Claude reviews and merges. Full text in
  `handoff/AGENT_PROTOCOL.md`.
- Other agents may commit to the shared `development` checkout while you work. Run
  `git status` and `git log origin/development..development` before committing or pushing, and
  never revert someone else's uncommitted change without asking.

## 9. Environment notes

- Windows 11. Run Python through the repo's venv: `.venv/Scripts/python.exe`.
- Tests: `.venv/Scripts/python.exe -m pytest -q`. Lint: `.venv/Scripts/python.exe -m ruff check .`
- In a worktree, set `PYTHONPATH=src` before running pytest, or the tests silently import the
  main repo's code instead of yours (details in `handoff/AGENT_PROTOCOL.md`).
- GPU server: SSH access, no scheduler, no sudo. Check nothing is already running
  (`pgrep -fa train_3seed_server.py`, `pgrep -fa train_ext_server.py`) before starting a job.
  Install with `scripts/server_requirements_pin.txt`; newer torch/transformers releases broke
  generation and checkpoint reloading in September.
- Kaggle (T4, weekly quota) is the fallback only.
- Every `git commit` runs gitleaks through pre-commit. If it refuses a commit, read the finding;
  do not bypass it with `--no-verify`. A false alarm goes in `.gitleaksignore` with a reason.
- Some JSON results files contain non-ASCII text. Open them with `encoding='utf-8'` or Windows
  will fail to decode them.

## 10. First ten minutes in a new session

1. Read this file.
2. `git status`, `git log --oneline -5`, `git log origin/development..development`.
3. `gh issue list --state open`.
4. Run the tests and lint (section 9).
5. Read `handoff/PAPER_REVISION_PLAN.md`, `handoff/WRITING_REVIEW_2026-10-01.md`, and the
   "Waiting on the user" section of `handoff/SECURITY_SCANS_2026-10-15.md`.
6. Ask the user which item to start with.
