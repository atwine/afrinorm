# Handoff Log

Shared status log for switching between Claude (Claude Code) and Devin on this project.
Whichever agent is picking up work, read the top entry first. Whichever agent just made
progress, add a new entry at the top before ending the session — don't wait to be asked.

Each entry: date, agent, branch worked on, what changed, what's next, anything the other
agent needs to know before touching the repo (open decisions, things mid-flight, gotchas).

---

## 2026-09-02 (2) — Claude (Claude Code)

**Branch:** `development` (no branch work this entry — repo housekeeping only)

**What changed:**
- Corrected the branch model. It's `development` → `staging` → `main`, not just
  `development` → `main` as originally set up — `staging` was missing. Added it (branched
  off `development`, pushed to `origin/staging`). All three branches currently point at the
  same commit (the scaffolding commit) since nothing has diverged yet.
- Repo pushed to GitHub: https://github.com/atwine/afrinorm (private). Default branch is
  `main`. `gh` auth needed a scope refresh (`workflow`) to push `.github/workflows/` — done.

**What's next:** unchanged — Phase 0 (pull AfriADR, build the eval harness). See the entry
below for full detail.

**Open decisions / things to know:**
- Branching rule, now accurate: new work branches off `development`, gets reviewed, merges
  to `development`. Promotion `development` → `staging` → `main` happens later, each step
  needs the user's explicit go-ahead — never push any of the three directly.

---

## 2026-09-02 — Claude (Claude Code)

**Branch:** `feature/project-scaffolding` (off `development`, not yet merged)

**What changed:**
- Repo initialized. Branching model in place: `main` (production, untouched beyond an
  initial placeholder commit) → `development` (integration branch) → feature branches.
- Full project scaffolding created: `src/afrinorm/` package (`cli.py`, `data/`, `eval/`,
  `models/`, `api/` — all empty stubs, no real logic yet), `configs/languages/TEMPLATE.yaml`,
  `pyproject.toml` (deps: torch, transformers, datasets, evaluate, sacrebleu, pyyaml, typer;
  optional groups `api` and `dev`), `tests/`, `docs/design.html` (copy of the full design doc —
  problem statement, methodology, dataset survey, phased plan), LICENSE (Apache-2.0),
  README, CHANGELOG.
- Nothing installed yet, no dependencies pulled, no data downloaded, no model code written.
  This commit is structure only.

**What's next (Phase 0 of the build plan, see `docs/design.html` Section 7):**
1. Pull the AfriADR benchmark (masakhane/AfriADR on HuggingFace) and inspect it directly.
2. Build the CER/WER/DER/WDER/BLEU/ChrF eval harness in `src/afrinorm/eval/` and validate it
   by reproducing a published number (mT5_base_yoruba_adr scores from Ayoola et al. 2026)
   before writing any training code.
3. Fill in the YAML config schema against all 5 AfriADR languages.

**Open decisions / things to know:**
- Package/env tool: using `uv` conventions in pyproject.toml (no `uv.lock` committed yet —
  hasn't been run). If picking this up in an environment without `uv`, plain
  `pip install -e .` from repo root works too.
- GitHub remote: not yet created. Repo is local-git-only so far — confirm with the user
  before pushing anywhere.
- Branching rule to keep following: no direct commits to `development` or `main`. New work
  in its own branch, merge to `development` only after the user has seen the diff and said
  go, `main` only reachable via a reviewed PR the user explicitly approves.
