"""Mailbox runner for GPU jobs on kla-ac-gpu-02 -- no AI runs on the server.

Claude (on the user's laptop) and this script talk only through a private
GitHub repo, the *mailbox*:

    jobs/<id>.json      a job, written by Claude: a task from TASKS plus options
    STOP                written by Claude or the user: no new jobs, stop the running one
    status/<id>.json    written here: waiting / running / done / failed / ...
    logs/<id>.log       written here: the job's output (capped)
    results/<id>/       written here: the result JSON and saved predictions
    heartbeat.json      written here at most hourly while idle

Cron calls `tick` every few minutes. A tick takes an OS file lock, syncs the
mailbox, and starts the oldest job that has not finished. The tick that
starts a job stays alive to supervise it (time limit, STOP, progress). Later
ticks find the lock held and exit.

The mailbox is treated as untrusted input:
  * A job is a choice from TASKS with checked options, never a command line.
  * Job state and process ids live in the runner's own work dir; the mailbox
    status files are an output copy and are never read back.
  * Nothing is read or written through a symlink inside the mailbox, and the
    clone has core.symlinks=false.
  * STOP is read from the fetched remote branch, so a broken local checkout
    can't hide it.
Code comes only from AfriNorm's `gpu-approved` branch (updated only when the
user merges a pull request), checked out in the runner's own folder. Jobs see
only GPU 1, numbered the way nvidia-smi numbers it (CUDA_DEVICE_ORDER).

Subcommands:
    tick CONFIG        one runner cycle (what cron calls)
    validate JOBFILE   check a job file without running it (Claude uses this)
    gpu-status         print GPU and torch facts (the `gpu_status` task)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

LANGS_3SEED = ("bbj", "fon", "ibo", "wol", "yor")
LANGS_EXT = ("ewe",)
JOB_ID = re.compile(r"^\d{4}-[a-z0-9][a-z0-9-]{0,39}$")
MAX_HOURS_CAP = 24.0
FINAL_STATES = frozenset({"done", "failed", "timed_out", "rejected", "interrupted", "stopped",
                          "wrong_gpu"})
JOB_FILE_CAP_BYTES = 64_000
RESULT_FILE_CAP_BYTES = 50_000_000  # GitHub refuses files over 100 MB
RESULTS_TOTAL_CAP_BYTES = 200_000_000
MESSAGE_CAP_CHARS = 300
HEARTBEAT_EVERY_SECONDS = 3600


class JobError(ValueError):
    """A job file the runner refuses to run. The message goes into status/<id>.json."""


class MailboxTampered(RuntimeError):
    """The mailbox contains something the runner must not follow, such as a symlink."""


@dataclass(frozen=True)
class Config:
    mailbox: Path
    code: Path
    work: Path
    python: str
    gpu_index: int = 1
    busy_mib: int = 2000
    gpu_probe: tuple[str, ...] = (
        "nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
    )
    process_probe: tuple[str, ...] = ("pgrep", "-f", r"train_(3seed|ext|joint)_server\.py")
    gpu_uuid_probe: tuple[str, ...] = (
        "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader",
    )
    apps_probe: tuple[str, ...] = (
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader",
    )
    code_branch: str = "gpu-approved"
    mailbox_branch: str = "main"
    poll_seconds: float = 30.0
    sync_seconds: float = 120.0
    progress_seconds: float = 900.0
    grace_seconds: float = 60.0
    log_cap_bytes: int = 5_000_000
    min_free_gb: float = 50.0          # don't start a job if the work disk has less free
    max_kept_checkpoints: int = 30     # refuse keep_checkpoint jobs beyond this many kept

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("mailbox", "code", "work"):
            raw[key] = Path(os.path.expanduser(raw[key]))
        raw["python"] = os.path.expanduser(raw["python"])
        for key in ("gpu_probe", "process_probe", "gpu_uuid_probe", "apps_probe"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)


@dataclass(frozen=True)
class Job:
    id: str
    task: str
    max_hours: float
    args: dict = field(default_factory=dict)


def _languages(value, allowed: tuple[str, ...]) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise JobError("languages must be a non-empty list of language codes")
    if not set(value) <= set(allowed):
        raise JobError(f"languages not allowed for this task; allowed: {list(allowed)}")
    if len(set(value)) != len(value):
        raise JobError("languages contains duplicates")
    return value


def _seeds(value) -> list[int]:
    if (not isinstance(value, list) or not value or len(value) > 10
            or not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100_000
                       for v in value)):
        raise JobError("seeds must be a list of 1-10 integers between 0 and 100000")
    if len(set(value)) != len(value):
        raise JobError("seeds contains duplicates")
    return value


def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100_000:
        raise JobError("seed must be an integer between 0 and 100000")
    return value


# Menu name -> Hugging Face model id. Only these two can be asked for.
MODELS = {"byt5-small": "google/byt5-small", "byt5-base": "google/byt5-base"}


def _model(value) -> str:
    if not isinstance(value, str) or value not in MODELS:
        raise JobError(f"model must be one of {sorted(MODELS)}")
    return value


def _epochs(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 50:
        raise JobError("epochs must be a number above 0 and at most 50")
    return float(value)


def _flag(name: str):
    def check(value) -> bool:
        if not isinstance(value, bool):
            raise JobError(f"{name} must be true or false")
        return value
    return check


@dataclass(frozen=True)
class Task:
    """Everything the runner knows about one menu entry."""
    script: str | None              # under scripts/ in the approved checkout; None = gpu-status
    options: dict                   # option name -> validator; anything else is rejected
    required: tuple[str, ...] = ()
    passes_seeds: bool = False


TASKS: dict[str, Task] = {
    "gpu_status": Task(script=None, options={}),
    "train_3seed": Task(
        script="train_3seed_server.py",
        options={"languages": lambda v: _languages(v, LANGS_3SEED), "seeds": _seeds,
                 "epochs": _epochs, "save_predictions": _flag("save_predictions"),
                 "keep_checkpoint": _flag("keep_checkpoint"), "model": _model},
        required=("languages", "seeds"), passes_seeds=True),
    "train_ext": Task(
        script="train_ext_server.py",
        options={"languages": lambda v: _languages(v, LANGS_EXT), "epochs": _epochs,
                 "save_predictions": _flag("save_predictions"), "seed": _seed},
        required=("languages",)),
    "train_joint": Task(
        script="train_joint_server.py",
        options={"languages": lambda v: _languages(v, LANGS_3SEED), "seeds": _seeds,
                 "epochs": _epochs, "save_predictions": _flag("save_predictions"),
                 "keep_checkpoint": _flag("keep_checkpoint")},
        required=("languages", "seeds"), passes_seeds=True),
}


def parse_job(raw) -> Job:
    if not isinstance(raw, dict):
        raise JobError("job file must contain a JSON object")
    if not set(raw) <= {"id", "task", "args", "max_hours"}:
        raise JobError("job may only have the fields id, task, args, max_hours")
    job_id = raw.get("id")
    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        raise JobError("id must look like 0001-short-name (4 digits, then lowercase letters, "
                       "digits or hyphens)")
    task = TASKS.get(raw.get("task")) if isinstance(raw.get("task"), str) else None
    if task is None:
        raise JobError(f"task must be one of {sorted(TASKS)}")
    max_hours = raw.get("max_hours")
    if (isinstance(max_hours, bool) or not isinstance(max_hours, (int, float))
            or not 0 < max_hours <= MAX_HOURS_CAP):
        raise JobError(f"max_hours must be a number above 0 and at most {MAX_HOURS_CAP:g}")
    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise JobError("args must be a JSON object")
    if not set(args) <= set(task.options):
        raise JobError(f"options not allowed for {raw['task']}; allowed: {sorted(task.options)}")
    missing = [name for name in task.required if name not in args]
    if missing:
        raise JobError(f"{raw['task']} needs options: {missing}")
    checked = {name: task.options[name](value) for name, value in args.items()}
    return Job(id=job_id, task=raw["task"], max_hours=float(max_hours), args=checked)


def read_regular_file(path: Path, cap: int) -> bytes:
    """Read a file that must be a plain file (not a symlink, not a directory) under `cap` bytes."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise JobError("job file disappeared") from None
    if not path.is_file() or path.is_symlink():
        raise JobError("job file must be a plain file, not a link or a folder")
    if info.st_size > cap:
        raise JobError(f"job file is larger than {cap} bytes")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        return handle.read(cap + 1)


def load_job(path: Path) -> Job:
    """Parse and check one job file, including that its id matches its file name."""
    data = read_regular_file(path, JOB_FILE_CAP_BYTES)
    try:
        raw = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise JobError(f"job file is not valid JSON: {type(exc).__name__}") from None
    job = parse_job(raw)
    if job.id != path.stem:
        raise JobError(f"id inside the file ({job.id}) must match the file name ({path.stem})")
    return job


def out_dir(cfg: Config, job_id: str) -> Path:
    return cfg.work / "out" / job_id


def build_argv(job: Job, cfg: Config) -> list[str]:
    """The exact command for a validated job. Paths live under cfg.work, never in the mailbox."""
    task = TASKS[job.task]
    if task.script is None:
        return [cfg.python, str(cfg.code / "scripts" / "gpu_runner.py"), "gpu-status"]
    out = out_dir(cfg, job.id)
    argv = [cfg.python, str(cfg.code / "scripts" / task.script),
            "--languages", ",".join(job.args["languages"]),
            "--output", str(out / "result.json"),
            "--work-dir", str(cfg.work / "scratch" / job.id)]
    if task.passes_seeds:
        argv += ["--seeds", ",".join(str(s) for s in job.args["seeds"])]
    if "epochs" in job.args:
        argv += ["--epochs", f"{job.args['epochs']:g}"]
    if "seed" in job.args:
        argv += ["--seed", str(job.args["seed"])]
    if "model" in job.args:
        argv += ["--model-name", MODELS[job.args["model"]]]
    if job.args.get("save_predictions"):
        argv += ["--predictions-dir", str(out / "predictions")]
    if job.args.get("keep_checkpoint"):
        argv += ["--keep-checkpoint-dir", str(cfg.work / "checkpoints" / job.id)]
    return argv


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_env() -> dict:
    # Never run a git-lfs download a mailbox .gitattributes/.lfsconfig could point
    # somewhere, and never stop to ask for a password from cron.
    return dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")


def git(repo: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True,
                          text=True, env=git_env())
    if check and done.returncode != 0:
        detail = done.stderr.strip() or done.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return done.stdout.strip()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pid_is_our_job(pid: int, cfg: Config) -> bool:
    """After a reboot a pid can belong to someone else; only touch it if it runs our code."""
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.exists():
        return os.name == "nt" and pid_alive(pid)  # no /proc on the Windows test machine
    try:
        return str(cfg.code) in cmdline.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False


class RunnerLock:
    """An OS-level lock: released by the kernel if the holding tick dies, so it never goes stale."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(path, "a+b")  # noqa: SIM115 -- held open until release()

    def acquire(self) -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            return False
        return True

    def release(self) -> None:
        self.handle.close()


def kill_tree(pid: int, grace_seconds: float) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False,
                       capture_output=True)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline and pid_alive(pid):
        time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def capped_bytes(src: Path, cap: int) -> bytes:
    if not src.exists():
        return b""
    size = src.stat().st_size
    with src.open("rb") as handle:
        if size <= cap:
            return handle.read()
        head = cap // 5
        first = handle.read(head)
        handle.seek(size - (cap - head))
        last = handle.read()
    return first + f"\n\n... [{size - cap} bytes cut from the middle] ...\n\n".encode() + last


def log_tail(path: Path, lines: int = 25) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 20_000))
        text = handle.read().decode("utf-8", errors="replace")
    return [line.rstrip() for line in text.splitlines()[-lines:]]


class LocalState:
    """The runner's own record of every job it has seen, in cfg.work/state/. Authoritative."""

    def __init__(self, cfg: Config):
        self.dir = cfg.work / "state"
        self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, job_id: str) -> dict:
        path = self.dir / f"{job_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except ValueError:
            return {}

    def update(self, job_id: str, **fields) -> dict:
        record = self.get(job_id)
        record.update(fields, id=job_id, updated_at=now_iso())
        tmp = self.dir / f"{job_id}.json.tmp"
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.dir / f"{job_id}.json")
        return record

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.json"))


class Mailbox:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = cfg.mailbox
        self.remote_ref = f"origin/{cfg.mailbox_branch}"

    def sync(self) -> None:
        """Fetch, then put our own commits on top. If that fails (conflict, force-push), drop
        the local copy and take the remote's: our state lives in work/ and is republished."""
        git(self.root, "config", "core.symlinks", "false")
        git(self.root, "fetch", "--quiet", "origin", self.cfg.mailbox_branch)
        rebase = subprocess.run(["git", "-C", str(self.root), "rebase", "--quiet",
                                 self.remote_ref], check=False, capture_output=True,
                                env=git_env())
        if rebase.returncode == 0:
            return
        git(self.root, "rebase", "--abort", check=False)
        git(self.root, "reset", "--quiet", "--hard", self.remote_ref)

    def stop_requested(self) -> bool:
        """Read STOP from the fetched remote branch, not from the working tree."""
        done = subprocess.run(["git", "-C", str(self.root), "cat-file", "-e",
                               f"{self.remote_ref}:STOP"], check=False, capture_output=True,
                              env=git_env())
        return done.returncode == 0

    def job_ids(self) -> list[str]:
        jobs = self.root / "jobs"
        if jobs.is_symlink():
            raise MailboxTampered("jobs/ is a symlink")
        if not jobs.is_dir():
            return []
        ids = []
        for path in sorted(jobs.glob("*.json")):
            if JOB_ID.fullmatch(path.stem):
                ids.append(path.stem)
            else:
                print(f"[{now_iso()}] ignoring job file with a bad name: {path.name[:60]!r}",
                      file=sys.stderr)
        return ids

    def _target(self, relative: str) -> Path:
        """A path inside the mailbox that is safe to write: no symlinked folder on the way,
        and any symlink already at the spot is removed (never followed)."""
        target = self.root / relative
        current = self.root
        for part in Path(relative).parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise MailboxTampered(f"{current.relative_to(self.root)} is a symlink")
            current.mkdir(exist_ok=True)
        if target.is_symlink():
            target.unlink()
        if target.resolve().parent != current.resolve():
            raise MailboxTampered(f"{relative} resolves outside its folder")
        return target

    def write(self, relative: str, data: bytes) -> None:
        try:
            target = self._target(relative)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
            with os.fdopen(os.open(target, flags, 0o644), "wb") as handle:
                handle.write(data)
        except OSError as exc:  # e.g. a plain file committed where a folder should be
            raise MailboxTampered(f"cannot write {relative}: {type(exc).__name__}") from None

    def write_status(self, record: dict) -> None:
        public = {k: v for k, v in record.items() if k != "pid"}
        self.write(f"status/{record['id']}.json", (json.dumps(public, indent=2) + "\n").encode())

    def publish(self, message: str) -> None:
        ours = [name for name in ("status", "logs", "results", "heartbeat.json")
                if (self.root / name).exists()]
        if not ours:
            return
        git(self.root, "add", "-A", "--", *ours)
        if not git(self.root, "diff", "--cached", "--name-only"):
            return
        git(self.root, "commit", "--quiet", "-m", message)
        for attempt in range(3):
            try:
                git(self.root, "push", "--quiet", "origin", f"HEAD:{self.cfg.mailbox_branch}")
                return
            except RuntimeError:
                if attempt == 2:
                    raise
                self.sync()


def gpu_busy(cfg: Config) -> str | None:
    """Why GPU 1 can't take a job right now, or None if it's free. Fails safe: anything the
    runner can't read counts as busy. Messages never include other people's processes."""
    try:
        probe = subprocess.run(list(cfg.gpu_probe), check=False, capture_output=True, text=True,
                               timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"GPU probe failed: {type(exc).__name__}"
    if probe.returncode != 0:
        return "GPU probe failed"
    used = None
    for line in probe.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == str(cfg.gpu_index):
            try:
                used = int(float(parts[1]))
            except ValueError:
                return f"GPU {cfg.gpu_index} memory reading unreadable: {parts[1][:20]!r}"
    if used is None:
        return f"GPU {cfg.gpu_index} not found in probe output"
    if used > cfg.busy_mib:
        return f"GPU {cfg.gpu_index} already has {used} MiB in use"
    try:
        procs = subprocess.run(list(cfg.process_probe), check=False, capture_output=True,
                               text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"process probe failed: {type(exc).__name__}"
    if procs.returncode == 0 and procs.stdout.strip():
        return "a hand-started training script is already running"
    return None


def _csv_rows(argv: tuple[str, ...]) -> list[list[str]] | None:
    try:
        done = subprocess.run(list(argv), check=False, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return [[cell.strip() for cell in line.split(",")] for line in done.stdout.splitlines()
            if line.strip()]


def job_on_wrong_gpu(cfg: Config, pid: int) -> bool:
    """True if our job's process holds memory on any card other than GPU `gpu_index`.
    Checked while the job runs, as a guard behind CUDA_VISIBLE_DEVICES. The process list
    is only read here, never written to the mailbox."""
    gpus, apps = _csv_rows(cfg.gpu_uuid_probe), _csv_rows(cfg.apps_probe)
    if gpus is None or apps is None:
        return False  # can't tell right now; the next check runs in poll_seconds
    ours = {row[1] for row in gpus if len(row) == 2 and row[0] == str(cfg.gpu_index)}
    return any(len(row) == 2 and row[0] == str(pid) and row[1] not in ours for row in apps)


def checkout_code(cfg: Config) -> str:
    """Check out the approved *branch* by its full name. A short name would let a tag called
    gpu-approved win over the branch, running code nobody approved."""
    ref = f"refs/remotes/origin/{cfg.code_branch}"
    git(cfg.code, "fetch", "--quiet", "--no-tags", "origin",
        f"+refs/heads/{cfg.code_branch}:{ref}")
    git(cfg.code, "checkout", "--quiet", "--force", "--detach", ref)
    return git(cfg.code, "rev-parse", "HEAD")


def reap_orphans(cfg: Config, state: LocalState) -> list[str]:
    """Jobs still marked running while we hold the lock lost their supervisor (reboot or
    crash). Kill them first, before touching the mailbox, so a broken mailbox can't keep
    an unsupervised job alive."""
    reaped = []
    for job_id in state.ids():
        record = state.get(job_id)
        if record.get("state") != "running":
            continue
        pid = int(record.get("pid") or 0)
        if pid_alive(pid) and pid_is_our_job(pid, cfg):
            kill_tree(pid, cfg.grace_seconds)
        state.update(job_id, state="interrupted", finished_at=now_iso(),
                     message="runner stopped while this job ran (reboot or crash); job killed")
        reaped.append(job_id)
    return reaped


def resource_problem(cfg: Config, job: Job) -> tuple[str, str] | None:
    """(state, reason) if the server can't take this job: 'waiting' for low disk (it may
    clear), 'rejected' for too many kept checkpoints (it won't clear on its own)."""
    cfg.work.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(cfg.work).free / 1e9
    if free_gb < cfg.min_free_gb:
        return "waiting", f"only {free_gb:.0f} GB free on the work disk (need {cfg.min_free_gb:g})"
    if job.args.get("keep_checkpoint"):
        kept_root = cfg.work / "checkpoints"
        kept = sum(1 for _ in kept_root.glob("*/*")) if kept_root.is_dir() else 0
        if kept >= cfg.max_kept_checkpoints:
            return "rejected", (f"{kept} checkpoints already kept on the server (limit "
                                f"{cfg.max_kept_checkpoints}); move or delete some first")
    return None


def collect_results(cfg: Config, box: Mailbox, job: Job) -> list[str]:
    out = out_dir(cfg, job.id)
    skipped, total = [], 0
    if not out.is_dir():
        return skipped
    for src in sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink()):
        size = src.stat().st_size
        rel = src.relative_to(out).as_posix()
        if size > RESULT_FILE_CAP_BYTES or total + size > RESULTS_TOTAL_CAP_BYTES:
            skipped.append(f"{rel} ({size} bytes, kept on the server)")
            continue
        total += size
        box.write(f"results/{job.id}/{rel}", src.read_bytes())
    return skipped


def script_error_count(cfg: Config, job: Job) -> int | None:
    result = out_dir(cfg, job.id) / "result.json"
    if not result.exists():
        return None
    try:
        return len(json.loads(result.read_text(encoding="utf-8")).get("errors") or {})
    except (ValueError, AttributeError, TypeError):
        return None


def job_env(cfg: Config) -> dict:
    # CUDA_DEVICE_ORDER makes CUDA number GPUs like nvidia-smi does, so "1" is the card the
    # busy probe checked and never the other team's GPU 0. Cron gives a bare environment and
    # the training scripts print accented text, so UTF-8 output is pinned.
    pythonpath = [str(cfg.code / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]
    return dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUDA_VISIBLE_DEVICES=str(cfg.gpu_index), PYTHONUNBUFFERED="1",
                PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(pythonpath))


def run_job(cfg: Config, state: LocalState, box: Mailbox, job: Job, commit: str) -> str:
    log_path = cfg.work / "logs" / f"{job.id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = build_argv(job, cfg)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# job {job.id} | code {commit} | {now_iso()}\n# argv: {argv}\n\n")
        log.flush()
        kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                  else {"start_new_session": True})
        proc = subprocess.Popen(argv, cwd=cfg.code, env=job_env(cfg), stdout=log,
                                stderr=subprocess.STDOUT, **kwargs)
    state.update(job.id, state="running", started_at=now_iso(), pid=proc.pid,
                 code_commit=commit, task=job.task, args=job.args, max_hours=job.max_hours,
                 message=None)
    try:
        return _supervise(cfg, state, box, job, proc, log_path, started)
    except BaseException as exc:
        # Never leave a job running without its time limit, STOP and GPU checks.
        if proc.poll() is None:
            kill_tree(proc.pid, 0)
        state.update(job.id, state="failed", finished_at=now_iso(),
                     message=f"runner error while supervising, job killed: {type(exc).__name__}")
        raise


def _supervise(cfg: Config, state: LocalState, box: Mailbox, job: Job, proc: subprocess.Popen,
               log_path: Path, started: float) -> str:
    box.write_status(state.get(job.id))
    box.publish(f"{job.id}: running")

    deadline = started + job.max_hours * 3600
    next_sync = started + cfg.sync_seconds
    next_progress = started + cfg.progress_seconds
    ended_by = None
    while proc.poll() is None:
        time.sleep(min(cfg.poll_seconds, max(0.05, deadline - time.monotonic())))
        now = time.monotonic()
        if now >= deadline and proc.poll() is None:
            kill_tree(proc.pid, cfg.grace_seconds)
            ended_by = "timed_out"
            break
        if job_on_wrong_gpu(cfg, proc.pid):
            kill_tree(proc.pid, 0)
            ended_by = "wrong_gpu"
            break
        if now >= next_sync:
            next_sync = now + cfg.sync_seconds
            try:
                box.sync()
            except RuntimeError as exc:
                print(f"[{now_iso()}] mailbox sync failed while supervising: {exc}",
                      file=sys.stderr)
            if box.stop_requested() and proc.poll() is None:
                kill_tree(proc.pid, cfg.grace_seconds)
                ended_by = "stopped"
                break
        if now >= next_progress:
            next_progress = now + cfg.progress_seconds
            try:
                box.write(f"logs/{job.id}.log", capped_bytes(log_path, cfg.log_cap_bytes))
                box.write_status(state.update(job.id, log_tail=log_tail(log_path),
                                              elapsed_minutes=round((now - started) / 60, 1)))
                box.publish(f"{job.id}: progress")
            except (RuntimeError, MailboxTampered) as exc:
                print(f"[{now_iso()}] progress update failed: {exc}", file=sys.stderr)
    proc.wait()

    final = state.update(
        job.id, state=ended_by or ("done" if proc.returncode == 0 else "failed"),
        finished_at=now_iso(), exit_code=proc.returncode,
        elapsed_minutes=round((time.monotonic() - started) / 60, 1),
        script_errors=script_error_count(cfg, job), log_tail=log_tail(log_path))
    final = state.update(job.id, results_not_copied=collect_results(cfg, box, job))
    box.write(f"logs/{job.id}.log", capped_bytes(log_path, cfg.log_cap_bytes))
    box.write_status(final)
    box.publish(f"{job.id}: {final['state']}")
    return final["state"]


def heartbeat(cfg: Config, box: Mailbox) -> None:
    marker = cfg.work / "last_heartbeat"
    last = float(marker.read_text(encoding="utf-8")) if marker.exists() else 0.0
    if time.time() - last < HEARTBEAT_EVERY_SECONDS:
        return
    box.write("heartbeat.json", (json.dumps({"last_idle_tick": now_iso()}) + "\n").encode())
    box.publish("runner: heartbeat")
    marker.write_text(str(time.time()), encoding="utf-8")


def tick(cfg: Config) -> str:
    """One cron cycle. Returns a one-word outcome (also printed for cron.log)."""
    lock = RunnerLock(cfg.work / "runner.lock")
    if not lock.acquire():
        return "busy"
    try:
        state, box = LocalState(cfg), Mailbox(cfg)
        reaped = reap_orphans(cfg, state)
        box.sync()
        for job_id in reaped:
            box.write_status(state.get(job_id))
        if reaped:
            box.publish("runner: marked interrupted jobs")
        if box.stop_requested():
            return "stopped"
        pending = [i for i in box.job_ids()
                   if state.get(i).get("state") not in FINAL_STATES | {"running"}]
        if not pending:
            heartbeat(cfg, box)
            return "idle"
        job_id = pending[0]
        try:
            job = load_job(box.root / "jobs" / f"{job_id}.json")
        except Exception as exc:  # noqa: BLE001 -- any job that can't be checked is rejected,
            # never retried: an unexpected error here would otherwise block the queue each tick.
            reason = str(exc) if isinstance(exc, JobError) else (
                f"job could not be checked ({type(exc).__name__})")
            box.write_status(state.update(job_id, state="rejected", finished_at=now_iso(),
                                          message=reason[:MESSAGE_CAP_CHARS]))
            box.publish(f"{job_id}: rejected")
            return "rejected"
        problem = resource_problem(cfg, job)
        if problem is None and (reason := gpu_busy(cfg)):
            problem = ("waiting", reason)
        if problem:
            outcome, reason = problem
            if state.get(job_id).get("message") != reason:
                extra = {"finished_at": now_iso()} if outcome == "rejected" else {}
                box.write_status(state.update(job_id, state=outcome, message=reason, **extra))
                box.publish(f"{job_id}: {outcome}")
            return outcome
        return run_job(cfg, state, box, job, checkout_code(cfg))
    finally:
        lock.release()


def gpu_status() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"time: {now_iso()}")
    print(f"python: {sys.version.split()[0]}  CUDA_VISIBLE_DEVICES={visible}  "
          f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}")
    smi = shutil.which("nvidia-smi")
    if smi and visible.isdigit():
        # Only our GPU, and no process list: the other team's jobs are not ours to publish.
        print(subprocess.run([smi, "-i", visible, "--format=csv",
                              "--query-gpu=index,name,memory.used,memory.total,utilization.gpu"],
                             check=False, capture_output=True, text=True).stdout)
    try:
        import torch
    except ImportError as exc:
        print(f"torch: not importable ({exc})")
        return 1
    print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"visible devices: {torch.cuda.device_count()}  "
              f"device 0: {torch.cuda.get_device_name(0)}")
        if smi and visible.isdigit():
            # Prove the card torch sees is physically nvidia-smi's GPU `visible`, by its UUID.
            want = subprocess.run([smi, "-i", visible, "--query-gpu=uuid", "--format=csv,noheader"],
                                  check=False, capture_output=True, text=True).stdout.strip()
            got = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
            want_id = want.lower().removeprefix("gpu-")
            same = bool(want_id) and got.lower().removeprefix("gpu-") == want_id
            print(f"GPU check: nvidia-smi GPU {visible} uuid={want}  torch device uuid={got}  "
                  f"-> {'CONFIRMED same card' if same else 'MISMATCH'}")
            if not same:
                return 2
    import afrinorm
    print(f"afrinorm imported from: {Path(afrinorm.__file__).resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tick").add_argument("config", type=Path)
    sub.add_parser("validate").add_argument("job_file", type=Path)
    sub.add_parser("gpu-status")
    args = parser.parse_args(argv)
    if args.command == "tick":
        print(f"[{now_iso()}] {tick(Config.load(args.config))}")
        return 0
    if args.command == "validate":
        try:
            job = load_job(args.job_file)
        except JobError as exc:
            print(f"REJECTED: {exc}")
            return 1
        print(f"OK: {job.id} -> {job.task} {json.dumps(job.args)} (max {job.max_hours:g} h)")
        return 0
    return gpu_status()


if __name__ == "__main__":
    sys.exit(main())
