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
  keep_checkpoint, `model` (`train_3seed` only: `byt5-small` or `byt5-base`) and `seed`
  (`train_ext` only, one integer). Anything else is rejected and nothing runs.
- **Only approved code runs:** the runner checks out `gpu-approved` into its own
  folder (`~/gpu-runner/code`). It never touches `~/afrinorm`.
- **GPU 1 only, four layers.** (1) The job sees only GPU 1 (`CUDA_VISIBLE_DEVICES`).
  (2) CUDA numbers cards the way nvidia-smi does (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), so
  "1" is always the same physical card. (3) A job starts only when GPU 1 has at most
  2000 MiB in use and no hand-started `train_*_server.py` is running; if it can't
  check, it waits. (4) While a job runs, the runner checks every poll which card the
  job's process holds memory on, and kills it as `wrong_gpu` if that is ever not
  GPU 1. The `gpu_status` task also prints "CONFIRMED same card" by comparing UUIDs.
- **Time limit** per job (`max_hours`, at most 24). After that the job is killed.
- **Kill switch:** a file named `STOP` in the mailbox. The runner reads it from
  GitHub's copy, stops the running job and takes no new ones until it is deleted.
- **After a reboot,** a job left as `running` is marked `interrupted`.
- **The mailbox is untrusted input.** Job state and process ids live in
  `~/gpu-runner/work/state/`; the `status/` files are only a copy for reading and
  are never read back. Nothing is read or written through a symlink, the mailbox
  clone has `core.symlinks=false`, job files are capped at 64 KB, results at 50 MB
  per file and 200 MB per job, and published messages never include other
  people's processes.
- **Locking** uses the OS file lock (`flock`), so a crashed tick never leaves a
  stale lock and two ticks can never both run a job.

## First-time setup (about 15 minutes, once)

1. Claude creates the mailbox repo and pushes `gpu-runs`. You merge the first PR
   into `gpu-approved`.
2. On the server, these lines make the runner's own copy of the approved code
   (reading only the GitHub address and SSH setting of `~/afrinorm`, never writing
   to it), then run the setup script from that copy:
   ```bash
   mkdir -p ~/gpu-runner && GIT_SSH_COMMAND="$(git -C ~/afrinorm config --get core.sshCommand || echo ssh)" git clone -q -b gpu-approved "$(git -C ~/afrinorm remote get-url origin)" ~/gpu-runner/code
   bash ~/gpu-runner/code/scripts/gpu_runner_setup.sh
   ```
3. The script checks GitHub's host key against GitHub's published fingerprint,
   then prints a public key. Send it to Claude, who adds it to the mailbox as a
   deploy key. Press Enter. The script finishes: it clones the mailbox, runs the
   runner's tests on Linux, and installs the cron line. It stops with a clear
   FAIL line at the first problem.
4. Dummy trial before real runs: a `gpu_status` job (proves GPU 1 by UUID), then a
   tiny Ewe job (a fraction of an epoch) to exercise training, predictions and
   results end to end.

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
`timed_out`, `stopped`, `rejected`, `interrupted`, `wrong_gpu`. While a job runs, its status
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
