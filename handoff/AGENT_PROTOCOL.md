# Agent protocol

This is the exact text to paste into whichever agent (Devin, Codex, or anything else) is being
handed a task from `TASKS.md`. It assumes the agent has local filesystem and git access to
this machine, but does NOT assume it has GitHub access — nothing here requires GitHub.

**If your assigned task is in `TASKS.md`'s Tier 3 section** (needs Kaggle/GPU/an LLM API),
read [`TIER3_PROTOCOL.md`](TIER3_PROTOCOL.md) instead of relying only on this file — Tier 3
tasks follow a different split: you write/update the Kaggle script, but you never run
`kaggle kernels push` or anything else that talks to Kaggle's API. That part is Claude's.

---

## Your assignment

1. Open `handoff/TASKS.md` in the main AfriNorm repo and find the row assigned to you (check
   the `Assigned to` column). It links to a task brief file — read that in full before doing
   anything else.
2. Your worktree already exists at the path given in that row's `Worktree / branch` column —
   a sibling folder next to the main repo, e.g. `../afrinorm-worktrees/<name>/`. `cd` there.
   It's a normal git checkout on your own branch; you don't need to create anything yourself.
3. Work only inside that worktree. Don't touch the main `AfriNorm/` folder, and don't touch
   any other agent's worktree folder — those are separate checkouts for a reason (so two
   agents working at the same time never collide on the same files).

## While working

- Stay inside the scope written in your task brief. If you think the task needs to grow
  beyond that scope, stop and say so in your status update rather than expanding it yourself.
- Commit as you go, with plain, honest commit messages describing what changed and why (no
  special tag needed — that's a Claude-specific convention, not required from you).
- Run the project's existing checks before considering anything done:
  ```
  ruff check .
  pytest
  ```
  **Your worktree does NOT have its own `.venv`** — worktrees share the main repo's git
  history but not its virtual environment. Run these checks using the *main* repo's `.venv`
  directly, from inside your worktree. Don't mark a task `blocked` over a missing `.venv` —
  this is expected, not a real blocker.

  **If your task touches anything under `src/` (not just docs/tests): plain `ruff check .`
  is fine, but `pytest` needs one more thing.** The main repo's `.venv` has `afrinorm`
  installed in *editable* mode, which resolves `import afrinorm` to the **main repo's**
  `src/`, not your worktree's copy — so running `pytest` naively from your worktree silently
  tests the wrong code (it won't even see your own changes). Set `PYTHONPATH` to your
  worktree's own `src/` first so your copy takes priority:
  ```
  PYTHONPATH=src ../../AfriNorm/.venv/Scripts/python -m ruff check .
  PYTHONPATH=src ../../AfriNorm/.venv/Scripts/python -m pytest
  ```
  (adjust the relative path if your worktree folder is nested differently). If you don't do
  this for a `src/`-touching task, your test run doesn't mean what it looks like it means —
  confirmed the hard way (code review finding, first real multi-agent run).
- **Do not push to GitHub, and do not touch `development`, `staging`, or `main`.** Those are
  reviewed and merged by Claude after your work is checked, not by you directly.
- **Do not edit `handoff/HANDOFF.md`** — that's the narrative session log Claude maintains.
  You only touch `handoff/TASKS.md`, and only your own row in it.

## When you're done (or stuck)

1. Make sure everything is committed inside your worktree — nothing left uncommitted.
2. Open `handoff/TASKS.md` in the main repo (not your worktree) and update **only your row**:
   set `Status` to `done` (or `blocked` if you're stuck and need input), and add one short
   sentence in a new `Report` column if the table doesn't already have one, describing what
   you did or what's blocking you.
3. Commit that single-row change from the **main repo directory**, not your worktree, with a
   message like `TASKS: mark T4 done (devin)`. Keep this commit small and fast (just your row)
   — the main repo directory is shared with Claude, who may be mid-review/mid-merge there at
   the same moment; a slow or broad commit risks tangling with that.
4. Stop there. Don't merge your own branch into anything — that's the review step, and it
   happens next, done by Claude.

## If something in the task brief is unclear

Don't guess silently on anything that changes behavior, an interface, or a public function
signature. Mark the row `blocked`, write what's unclear in the report note, and stop — the
user or Claude will clarify and hand it back to you.
