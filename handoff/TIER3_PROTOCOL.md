# Tier 3 protocol — Kaggle/GPU/API-dependent tasks

Tier 1/2 tasks (T1-T6) worked with agents doing the entire task themselves, start to finish.
Tier 3 is different: these tasks need `kaggle kernels push` and real GPU quota, and that comes
with real risk (a live external action spending a finite, shared resource) and real hard-won
knowledge from this project's history (see below) that's easy to violate by accident. Agreed
with the user: **the split for Tier 3 is agent does the prep, Claude does the Kaggle part.**

## The split

**The assigned agent (Devin/Codex):**
- Writes or modifies the Kaggle kernel script itself (`scripts/kaggle/<name>/*.py` +
  `kernel-metadata.json`) inside its own worktree, same as any other task.
- Reasons through the methodology — what the script should measure, what config it needs,
  what the expected/previous numbers were, so the diff is correct and well-motivated.
- Writes or updates any local (non-Kaggle) tests that can run without a real model —
  same pattern as `tests/test_byt5.py`'s mocking approach.
- **Does NOT run `kaggle kernels push`, `kaggle kernels status`, or anything else that talks
  to Kaggle's API.** Does not need `~/.kaggle/kaggle.json` and should not go looking for it.
- Reports `done` in `TASKS.md` the same way as Tier 1/2, but the report should say clearly:
  "script ready for Claude to run on Kaggle" — this is not the same as the task being finished.

**Claude:**
- Reviews the agent's script the same way any other task gets reviewed (read the diff, verify
  against the task brief, run `ruff`/local `pytest`).
- Then, and only then, actually pushes it to Kaggle (`scripts/kaggle/run_kernel.py` or the
  equivalent manual `kaggle kernels push` + poll), using the credentials already configured
  on this machine.
- Owns the "don't touch it while it's running" discipline — poll status only, never re-invoke
  the push step mid-run (this project already made that exact mistake once this session; see
  `handoff/HANDOFF.md` entry (18) and the fix documented in `scripts/kaggle/run_kernel.py`
  itself).
- Pulls results with `--output-file-pattern` (never a full unfiltered pull — a real checkpoint
  is multi-GB and this has broken a connection mid-download before), reviews the actual
  numbers, and reports back to the user before merging anything.

## Hard-won Kaggle knowledge every Tier 3 script needs to respect

These aren't optional style points — violating any of these has caused a real incident on this
project already:

- **Pin `"machine_shape": "NvidiaTeslaT4"`** in `kernel-metadata.json`. Kaggle's default GPU
  assignment can be a Tesla P100, whose compute capability is no longer supported by the
  current PyTorch build Kaggle ships — `torch.cuda.is_available()` returns `True` while every
  real op fails.
- **Never let a training run keep every language's intermediate checkpoints simultaneously** —
  use `afrinorm.models.byt5.cleanup_intermediate_checkpoints` (already exists, don't
  reimplement it). This caused a real disk-quota exhaustion mid-run before it was centralized.
- **If more than one `kernel_sources` entry could mount the same `<lang>/final` path, use
  `scripts/kaggle/rescore_no_ngram/rescore_no_ngram.py`'s `select_checkpoint()` pattern** (sort
  deterministically, prefer the expected source, warn loudly on fallback) — never
  `rglob(...)[0]` on an unordered match. A real checkpoint-selection bug here went undetected
  for a while.
- **Pin `no_repeat_ngram_size=0`** (the corrected library default) unless the specific point of
  the script is to reproduce a historical number that used a different value — in which case
  pin the old value *explicitly*, with a comment, matching `train_yor_fix.py`/
  `train_fon_fix.py`. Relying silently on "whatever the library default happens to be" broke
  reproducibility once already.
- **Set `enforce_skeleton` deliberately** (T4's new parameter, default `True`) — same
  reasoning as above: pin explicitly if reproducing a historical number.
- Read `README.md`'s "GPU (Kaggle)" section and the relevant existing sibling script in
  `scripts/kaggle/` in full before writing a new one — most Tier 3 tasks are close variations
  on a pattern that already exists.

## Reviewing an agent's Tier 3 script submission

Before pushing anything to Kaggle, Claude should specifically check the agent's script against
the list above — a script that looks reasonable but violates one of these will waste real GPU
quota, not just produce a wrong number. Treat this checklist as load-bearing, not a formality.
