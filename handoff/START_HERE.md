# START HERE: AfriNorm session handoff

Snapshot taken 2026-10-15 by Claude (Claude Code). Read this file first in any new session. It
tells you what the project is, where it stands, what is open, and the rules for working here.
The full history lives in `handoff/HANDOFF.md`; you do not need to read all of it to start.

Everything in this file was checked against the repository on the snapshot date, not recalled.
If something here disagrees with the repository, trust the repository and fix this file.

## Update 2026-12-08: repos moved to D:, docs site live (start here)

- **New location.** This repository is now `D:\GitHub Repos\AfriNorm\afrinorm`, beside
  `afrinorm-worktrees` and `afrinorm-docs`. The old OneDrive copy is retired. Details: HANDOFF.md
  entry 65.
- **Docs site live:** https://atwine.github.io/afrinorm-docs/ (repo `atwine/afrinorm-docs`).
- **Open for the user:** author list (paper's seven vs `CITATION.cff`'s six), merging
  `docs/readme-slim` into `development`, and the reviews of the paper (still out, entry 64).

## Update 2026-10-28, evening: first draft sent for review (start here)

- **The paper is out for review.** The user shared it on Google Drive with colleagues on
  2026-10-28. The snapshot that went out is locked read-only in `build/locked/`
  (`..._1727_first-draft-sent-for-review.docx`, with the `..._1715_...` copy kept in case the
  upload predates the reference fixes); see HANDOFF.md entry 64. Git tag:
  `paper-draft-1-sent-for-review`.
- **Do not edit the paper** until the reviews come back. Then: save the reviewed .docx from Drive
  under `build/reviews/`, compare it with the locked copy, and work through the colleagues'
  suggestions and comments one by one with the user.
- **Deferred until after the review** (HANDOFF.md entry 63): the Section 8.1 placeholders, journal
  formatting, the 8.3 ethics question, Appendix A's GPU and vLLM versions, syncing the Word text
  into the repository, the server models and the GitHub push.

## Update 2026-10-28, afternoon: first draft locked (superseded by the evening update above)

- **Paper.** The user read and settled every tracked change and called the result a first draft.
  It is locked, read-only, at `build/locked/AfriNorm_paper_2026-10-28_1350_first-draft.docx`;
  the working file `build/AfriNorm_paper_draft_2026-10-20.docx` may change after this. One
  comment remains (C30, section pointers in the Discussion). Details: HANDOFF.md entry 60.
- **Next, when the user returns:**
  1. The References check against live records, including removing the "Verification note" line
     and the Cohen and Pinter DOI.
  2. Appendices B to F, with the pointers-first read-aloud method (Appendix A still says "128
     subword tokens").
  3. Sync the Word text back into `PAPER_DRAFT.md`, and the table and figure scripts to the new
     numbering and captions.
- **Branches.** `paper/figure-fixes` was pushed to GitHub on 2026-10-28 at the user's request,
  as its own branch; it is not merged anywhere. It also carries `development`'s one unpushed
  commit (4cb10d8), but GitHub's `development`, `staging` and `main` were not changed. Merging
  into `development` still needs code and security review and the user's yes.

## Update 2026-10-28, night (superseded by the afternoon update above)

Stopped late on 2026-10-28 at the user's request. Pick up from here.

- **Paper.** The live text is still the Word file `build/AfriNorm_paper_draft_2026-10-20.docx`
  (gitignored, on the user's laptop). Its newest tracked changes (author "Claude", 71 edits) are
  the plain-English read-aloud pass: HANDOFF.md entry 59. The user has not read or accepted them
  yet. Five comments remain in the file: the user's three on 3.1 and 3.5 (now addressed) and two
  older ones that were addressed earlier; all can be resolved.
- **Locked copies** (read-only, SHA-256 in `build/locked/SHA256SUMS.txt`): the file before the
  user's first comment round (2026-10-27 19:08) and after they accepted it (2026-10-28 00:37).
- **First thing tomorrow:** the user reads the Word file and accepts or rejects the read-aloud
  changes. Then, in this order:
  1. The References check against live records, including removing the "Verification note"
     line from the reference list, and the Cohen and Pinter DOI.
  2. Appendices B to F, with the same pointers-first read-aloud method (Appendix A still says
     "128 subword tokens").
  3. Sync the Word text back into `PAPER_DRAFT.md`, and update `make_paper_tables.py` and
     `make_paper_figures.py` to the new numbering (Table G1, Figure G1, Table 7 as one table) and
     the shorter captions.
- **Writing rule:** for every paragraph, write two or three plain pointers of what it must say,
  then simple professional English; reread as if aloud (HANDOFF.md entry 59).
- **Branches.** `paper/figure-fixes` is local only (no upstream). It holds the redrawn Figures 1
  and 2, `PAPER_SOURCES.md` and handoff entries 56 to 59, on top of `development`.
  `development` is one commit ahead of GitHub. `main` has merged PR #13 from `staging`. Nothing
  was pushed in this session; push only with the user's yes, after code and security review.

## Update 2026-10-21 (read this first)

- **Paper.** The live text is the user's Word file `build/AfriNorm_paper_draft_2026-10-20.docx`,
  not `PAPER_DRAFT.md`. The file is gitignored and exists only on the user's laptop.
  - The Abstract, Introduction, Related Work and Methods (Sections 3 and 4) have been rewritten
    there as tracked changes, so `PAPER_DRAFT.md` is behind for those sections.
  - For the status and next steps, read `HANDOFF.md` entry 56.
- **Branches.** `development` and `staging` are both at 746e749 on GitHub. `development` has one
  more local commit (this update) that is not pushed.

## Update 2026-10-20 (read this before the 2026-10-15 snapshot below)

Parts of the snapshot below are out of date. As of the evening of 2026-10-20:

- **Branches.** `development` and `staging` both point at c233f1c on GitHub. `staging` is 110
  commits ahead of `main` and behind on nothing. `main` still holds the 2026-09-15 code. The next
  step is the pull request from `staging` into `main`: run the Open Code Review delegate review
  and `interrogate` first (the GPU runner is security-sensitive), and `unslop` the PR text. Only
  the user merges it.
- **GPU code.** `gpu-approved` (joint training, model-size and seed options, the mailbox runner)
  was merged into `development` on 2026-10-20, so the code behind every result is on
  `development` and `staging`.
- **Paper.** Every section of `PAPER_DRAFT.md` has had a claim-by-claim review (HANDOFF.md
  entries 45 to 53). The target journal is Language Resources and Evaluation (decision Q2). The
  headline results are now five seeds (paper Table 2), not the three-seed table in Section 2
  below.
- **Handoff log.** Since 2026-10-19, new entries in `HANDOFF.md` are numbered and added at the
  bottom (42 onward). Read the last few entries; the latest is 55.
- **CI.** gitleaks and Semgrep pass on both branches. The pip-audit job fails on real advisories
  in the two pins files, which is expected until the user decides item 2 of
  `handoff/SECURITY_SCANS_2026-10-15.md`.
- **Checks.** 262 tests pass (2 symlink tests skip on Windows); ruff is clean.
- **Decided 2026-10-27 (release step, not yet done):** before the repo goes public, remove the
  `input` and `reference` sentences from every committed prediction file
  (`results/gpu/*/predictions/*.jsonl`, 31 files), keeping the model outputs and scores. The
  paper's Section 9.1 and the README keep "does not redistribute", which becomes true only
  after this step. Figure 1 and the error analysis read those sentences, so their scripts must
  then fetch the corpora through the loaders. See HANDOFF entry 57.
- **Waiting on the user:** protecting the
  approved GPU branch, which GitHub does not enforce on this plan; removing server details from
  `results/gpu/` and leaving `handoff/` out of any public release; the pip-audit advisories; the
  author-affiliation mapping in the paper's front matter.
- **Proposed follow-ups:** fix the GPU runner state bug and hardening items through a `gpu-runs`
  PR; make the joint model usable from `afrinorm restore` and record the joint runs' validation
  CER (both needed before the planned Hugging Face release).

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
Bambara and Twi did not extend because their MAFAND-MT text carries almost no diacritic marks:
none in the Bambara test split, one in the Twi test split (`results/mafand_diacritic_coverage.json`).

## 3. State of the repository at this snapshot

- **Branch:** `development` is the working branch for all paper work. Local and `origin` were
  in sync before this snapshot's commits.
- **Promotion gap (2026-10-15; superseded, see the update above):** `development` was about 26
  commits ahead of `main` and 34 ahead of `staging`.
- **Checks:** `pytest` passes (173 tests, about 110 s on CPU). `ruff check .` is clean (one
  import-order fix was committed at this snapshot).
- **Other worktree:** `../afrinorm-worktrees/codex-t11-bam-twi-better-data-source` on branch
  `agent/codex/t11-bam-twi-better-data-source`. This is task T13 (a better Bambara/Twi data
  source), parked on purpose because the Bamádába source has no explicit reuse licence. Do not
  delete it or merge it without the user.
- **Security scanners are set up (2026-10-15) and run in CI on every push since 2026-10-20.**
  gitleaks runs on every commit; gitleaks, pip-audit and Semgrep run in CI on every push. Always
  ask the user before pushing. First results and open decisions:
  `handoff/SECURITY_SCANS_2026-10-15.md`. The CI `python-deps` job fails on real advisories in
  the pins files (its install errors were fixed on 2026-10-20; see that file, "Waiting on the
  user", item 2). Commits in the parked T13 worktree are refused by the shared pre-commit hook
  until its branch picks up `.pre-commit-config.yaml`.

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
| #17 | P1.2: test whether NFD vs NFC counting explains the 3x CER/DER gap in Table 4 | **Run 2026-10-15: NFD ruled out** (`results/reproduce_ayoola_yad_nfd.json`). Paper edit parked; GitHub issue still open |
| #18 | P1.6: BiLSTM-CRF with 3 matched seeds on `ibo`/`yor` | **Run 2026-10-15/16** (`results/bilstm_crf_baseline_3seed.json`). Paper edit parked; GitHub issue still open |
| #22 | P2.4: generate the 5 figures from the placeholders in `PAPER_DRAFT.md` | Figure 4 best after #18 |
| #16 | P0.2: strip drafting scaffolding (header, verification note, placeholder authors) | Do last, at submission |

**Needs GPU time** (server `kla-ac-gpu-02`, 2x A100 80GB; see `docs/DEVELOPMENT.md`)

| Issue | Item | Estimate |
|---|---|---|
| #19 | P1.8: one Ewe run, CER selection at 5 epochs, to separate selection from epoch budget | About 20 min |
| #20 | P2.1: per-diacritic-mark error analysis for `bbj`/`fon`, new Section 5.5 | Retrain first: no predictions or checkpoints were kept (section 6) |
| #21 | P2.2 remainder: skeleton-projection on/off ablation, all 5 languages | Retrain first, one seed per language (section 6) |
| #23 | P3.1: seeds 45 and 46 for all 5 languages | About 4 GPU-hours |
| #24 | P3.2: 3-shot LLM condition | About 1 GPU-day |
| #25 | P3.3: one joint multilingual model (the paper's strongest thesis test; optional) | 3 to 4 GPU-hours per seed |

**Waiting on a user decision**

| Issue | Item |
|---|---|
| #27 | Choose the target journal (shortlist: Language Resources and Evaluation, ACM TALLIP, Computer Speech & Language, Natural Language Processing Journal; optional companion JOSS paper) |
| #26 | When to make the repo public, publish HuggingFace checkpoints, and finalise `CITATION.cff`. The checkpoints no longer exist (section 6), so publishing them means retraining |

**Older open issues** (lower priority, filed before the revision plan): #12 pre-registered
complexity prediction for a new language; #14 final repo polish (logo, README, onboarding);
#15 BiLSTM-CRF on `bbj`/`fon`/`wol` (**run 2026-10-16**, same results file as #18; GitHub issue still open).

## 6. Found at this snapshot and not yet in the tracker

`handoff/WRITING_REVIEW_2026-10-01.md` was sitting untracked in the repo. It came from two tests
of a paper-writing skill that used this repo as a test bed. It lists 14 items; none has a
GitHub issue yet. Committed at this snapshot so it is no longer at risk of being lost.

**Item 1 (Bambara DER) is fixed (2026-10-15).** The Bambara MAFAND-MT test split contains no
combining marks at all (`ɛ`, `ɔ`, `ɲ`, `ŋ` are base letters, not marks), so DER has an empty
denominator and the harness reports 0.0 by default. The old "86% undiacritized" figure came
from `train_ext.json`'s mislabelled `fraction_test_examples_with_zero_diacritics`, which measures
input == reference; for Bambara the other 14% differ only by non-breaking spaces. Twi's test
split has a single marked letter. Section 5.4, the abstract, the Figure 5 spec and Section 7 now
say this, backed by `scripts/mafand_diacritic_coverage.py` and
`results/mafand_diacritic_coverage.json`. The review's own explanation of item 1 is wrong and
was left as written.

The other 13 items are unverified claims or reference-list gaps (for example, "the majority of
African-language digital text" has no source, several BibTeX entries use "and others", Malema
still lacks page numbers, Imam et al. (2025) is in the outline but not the draft). The review
also asks the user three questions: keep or soften "most African-language digital text"; keep
"to our knowledge" or run a literature search first; and how the abstract should describe code
availability while the repo is private.

**Readiness audit (2026-10-15, HANDOFF entry 33).** A full read of the draft against `results/`
found every table number correct, and three problems nobody had flagged:

- **No trained model or per-sentence prediction survives.** `scripts/_server_run_harness.py`
  deletes each checkpoint after scoring, and only aggregate scores were saved (the zero-shot LLM
  files hold scores and the prompt, no predictions). So #20 and #21 need retraining, and so does
  publishing checkpoints (#26). Not yet confirmed on the GPU server.
- **Ewe epoch reasoning used the test split's 63%;** the training split is 51%. Fixed in
  Section 5.4 and the abstract.
- **Appendix C claimed the LLM predictions were saved.** Fixed.

**Novelty restated (2026-10-15, HANDOFF entry 34).** A reference audit and literature search
(FastTrack connector plus Consensus) found earlier multi-language work the draft ignored: De Pauw
et al. 2007 (one method, seven African languages), Scannell 2011 (an open-source package, more
than 100 languages), Chen et al. 2024 (36 African languages, complexity metrics, no released
implementation) and Yo-ByT5 (Gali and Muhammad, October 2026, ByT5-small for Yorùbá). The user
chose to frame AfriNorm as the neural-era successor to the statistical multi-language tools, with
the evaluation protocol as the second contribution. The abstract, Sections 1, 2 and 8 were
rewritten with the `paper-writing-coach` skill; 7 references were added. This also settled review
questions 1 (narrowed and cited to Scannell) and 2 ("to our knowledge" kept once, on the narrowed
claim). Question 3 (code availability) is still open: the abstract has no availability sentence.

Still open:
- **§5.1 Wolof/Yorùbá "swap" is confounded.** The earlier single-seed Wolof DER (0.150) came from
  `max_length=256` and loss-based selection (`results/rescore_no_ngram.json`); in all three final
  seeds Wolof beats Yorùbá. The swap reflects protocol changes, not seed noise. §5.1 and the
  matching §6 sentence need correcting. The new abstract and introduction do not rely on it.
- **Reference fixes from the audit:** Ayoola's given name (record: Joshua I.); Reasat 2023 is
  first-authored by Ansary and published at LREC-COLING 2024; Siminyu's co-author Túbọ̀sún
  misspelled; Stankevičius 2022 has 5 authors and a published Applied Sciences version; Adelani
  2022 published at NAACL; DOIs and full author lists for the older entries; Malema byline and
  journal details unconfirmed; Cohen & Pinter "pre-registered prediction" claim in §6 not in their
  abstract.
- §5.2 should discuss the LLM debate (Toyin et al. 2026 found LLMs ahead; Ayoola and Olukanmi
  2026 found the fine-tuned model ahead). §3 could cite the ÌròyìnSpeech corpus (Túbọ̀sún et al.,
  arXiv 2610.05366) for Yorùbá Unicode normalisation failures.
- Not started: figures; Yorùbá web-data claim in §5.2 is unsourced; author list,
  acknowledgements, funding, competing interests and author contributions; ethics determination
  (Section 9.3).

## 7. Suggested first moves (confirm with the user before starting)

**Current focus (user decision, 2026-10-15): run the remaining experiments before editing the
paper further.** The plan, with local versus GPU and time estimates, is `handoff/RUN_PLAN.md`;
paper edits waiting on those results are in `handoff/PENDING_PAPER_EDITS.md`.

The user decides the order. A reasonable proposal to put to them:

1. Get the user's answer on review question 3 (code availability in the abstract); questions 1
   and 2 were settled with the novelty rewrite. The journal (#27) is deferred by the user until
   the paper is closer.
2. ~~Fix the confirmed Bambara error~~ (done 2026-10-15, see section 6).
3. ~~Full reference audit and literature search~~ (done 2026-10-15); apply its reference fixes
   and correct the confounded §5.1 Wolof/Yorùbá claim (section 6).
4. ~~Run the cheap CPU experiments #17, #18 and #15~~ (done 2026-10-16; paper edits they need are
   section 1A of `handoff/PENDING_PAPER_EDITS.md`). Still to run: #19 (about 20 min GPU). Decide whether one GPU
   session (script changed to keep predictions and the best checkpoint) should cover #20, #21,
   #23 and the HuggingFace checkpoints together.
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
