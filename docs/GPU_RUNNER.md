# GPU runner: training on kla-ac-gpu-02 without copy-paste

Claude runs on the laptop. Training runs on the organization's GPU server. No AI
runs on the server, and nobody copies commands between them. They pass files
through a private GitHub repo, the **mailbox** (`atwine/afrinorm-gpu-mailbox`).

```
Claude (laptop)              GitHub mailbox                    kla-ac-gpu-02
jobs/0002-ewe.json   ──►   jobs/                    ──►   runner (cron, every 5 min)
                                                            checks the job, runs it on GPU 1
reads status, logs   ◄──   status/ logs/ results/   ◄──   pushes status, log, results
```

## Who does what

| Who | What |
|---|---|
| The user | Merges pull requests into `gpu-approved` (one tap in the GitHub app). Watches from the phone via Claude's Remote Control. Runs the setup script once. |
| Claude | Writes job files, reads results, fixes code on `gpu-runs`, opens the PR. Cannot push to `gpu-approved` or merge PRs (blocked by `~/.claude/hooks/gpu_approval_gate.py`). |
| The runner (`scripts/gpu_runner.py`) | Plain Python, no AI. Runs only menu tasks, only code from `gpu-approved`, only on GPU 1, one job at a time. |

## Safety rules the runner enforces

- **A job is a menu choice, not a command.** Tasks: `gpu_status`, `train_3seed`,
  `train_ext`. Options are checked: languages, seeds, epochs, save_predictions,
  keep_checkpoint. Anything else is rejected and nothing runs.
- **Only approved code runs:** the runner checks out `gpu-approved` into its own
  folder (`~/gpu-runner/code`). It never touches `~/afrinorm`.
- **GPU 1 only.** A job starts only when GPU 1 has at most 2000 MiB in use and no
  hand-started `train_*_server.py` is running. If it can't check, it waits.
- **Time limit** per job (`max_hours`, at most 24). After that the job is killed.
- **Kill switch:** a file named `STOP` in the mailbox. The runner stops the
  running job and takes no new ones until the file is deleted.
- **After a reboot,** a job left as `running` is marked `interrupted`.

## First-time setup (about 15 minutes, once)

1. Claude creates the mailbox repo and pushes `gpu-runs`. You merge the first PR
   into `gpu-approved`.
2. On the server, these two lines fetch the approved setup script without
   changing the files in `~/afrinorm`, then run it:
   ```bash
   git -C ~/afrinorm fetch origin gpu-approved && git -C ~/afrinorm show FETCH_HEAD:scripts/gpu_runner_setup.sh > ~/gpu_runner_setup.sh
   bash ~/gpu_runner_setup.sh
   ```
3. The script prints a public key. Send it to Claude, who adds it to the mailbox as
   a deploy key. Press Enter. The script finishes: it clones the repos, runs the
   runner's tests on Linux, and installs the cron line.

## Running a job (Claude)

Job file `jobs/<id>.json`, where the id is 4 digits, a hyphen and a short name.
The file name must match the id.

```json
{"id": "0002-ewe-5ep", "task": "train_ext", "max_hours": 1.5,
 "args": {"languages": ["ewe"], "epochs": 5, "save_predictions": true}}
```
```json
{"id": "0003-seeds-45-46", "task": "train_3seed", "max_hours": 10,
 "args": {"languages": ["bbj", "fon", "ibo", "wol", "yor"], "seeds": [45, 46],
          "save_predictions": true, "keep_checkpoint": true}}
```

Before pushing: `python scripts/gpu_runner.py validate jobs/<id>.json`. Then commit,
`git pull --rebase`, and push to the mailbox's `main` (retry on a race with the
runner's own pushes).

States in `status/<id>.json`: `waiting` (GPU busy), `running`, `done`, `failed`,
`timed_out`, `stopped`, `rejected`, `interrupted`. While a job runs, its status
gets a log tail about every 15 minutes. `script_errors` counts per-seed failures
that the training script caught; it can be nonzero even when the state is `done`.

Results land in `results/<id>/` (result JSON, predictions). Kept checkpoints stay
on the server in `~/gpu-runner/work/checkpoints/<id>/`, too big for git.

## When a run fails

Claude reads `logs/<id>.log`, fixes the code on `gpu-runs`, and updates the PR
into `gpu-approved`. It buzzes the user's phone ("tap needed"). Nothing new runs
until the PR is merged. Then Claude queues the job again under a new id.

## Stopping everything

- Pause: add `STOP` to the mailbox (from the GitHub app or by Claude).
- Remove for good, on the server: `crontab -l | grep -v afrinorm-gpu-runner | crontab -`.

The decision log for how this was built is `handoff/gpu_runner/decisions.tsv`.
