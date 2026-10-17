"""Mailbox runner for GPU jobs on kla-ac-gpu-02 -- no AI runs on the server.

Claude (on the user's laptop) and this script talk only through a private
GitHub repo, the *mailbox*:

    jobs/<id>.json      a job, written by Claude: a task name from TASKS plus options
    STOP                written by Claude or the user: no new jobs, stop the running one
    status/<id>.json    written here: waiting / running / done / failed / ...
    logs/<id>.log       written here: the job's output (capped)
    results/<id>/       written here: the result JSON and saved predictions
    heartbeat.json      written here at most hourly while idle, so a silent runner shows up

Cron calls `tick` every few minutes. A tick takes a lock, pulls the mailbox,
and starts the oldest job that has no final status. The tick that starts a
job stays alive to supervise it: it enforces the time limit, watches for
STOP, and pushes progress. Later ticks find the lock held and exit.

What keeps it safe:
  * A job is a choice from TASKS with checked options, never a command line.
  * Code comes only from AfriNorm's `gpu-approved` branch, which only the user
    can update (by merging a pull request). The job runs that checkout, with
    PYTHONPATH pointing at its `src/`, so the approved code is what imports.
  * Only GPU 1 is visible to the job (CUDA_VISIBLE_DEVICES), and a job only
    starts when GPU 1 is idle and no hand-started training is running.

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
FINAL_STATES = frozenset({"done", "failed", "timed_out", "rejected", "interrupted", "stopped"})
RESULT_FILE_CAP_BYTES = 50_000_000  # GitHub refuses files over 100 MB; stay well under
HEARTBEAT_EVERY_SECONDS = 3600


class JobError(ValueError):
    """A job file the runner refuses to run. The message goes into status/<id>.json."""


# --------------------------------------------------------------------------- config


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
    process_probe: tuple[str, ...] = ("pgrep", "-af", r"train_(3seed|ext)_server\.py")
    code_branch: str = "gpu-approved"
    mailbox_branch: str = "main"
    poll_seconds: float = 30.0
    sync_seconds: float = 120.0
    progress_seconds: float = 900.0
    grace_seconds: float = 60.0
    log_cap_bytes: int = 5_000_000

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("mailbox", "code", "work"):
            raw[key] = Path(os.path.expanduser(raw[key]))
        raw["python"] = os.path.expanduser(raw["python"])
        for key in ("gpu_probe", "process_probe"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)


# --------------------------------------------------------------------------- jobs


@dataclass(frozen=True)
class Job:
    id: str
    task: str
    max_hours: float
    args: dict = field(default_factory=dict)


def _languages(value, allowed: tuple[str, ...]) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise JobError("languages must be a non-empty list of language codes")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise JobError(f"languages not allowed for this task: {unknown}; allowed: {list(allowed)}")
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


def _epochs(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 50:
        raise JobError("epochs must be a number above 0 and at most 50")
    return float(value)


def _flag(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise JobError(f"{name} must be true or false")
    return value


# Each task: allowed option names -> validator. Anything else is rejected.
TASKS: dict[str, dict] = {
    "gpu_status": {},
    "train_3seed": {
        "languages": lambda v: _languages(v, LANGS_3SEED),
        "seeds": _seeds,
        "epochs": _epochs,
        "save_predictions": lambda v: _flag(v, "save_predictions"),
        "keep_checkpoint": lambda v: _flag(v, "keep_checkpoint"),
    },
    "train_ext": {
        "languages": lambda v: _languages(v, LANGS_EXT),
        "epochs": _epochs,
        "save_predictions": lambda v: _flag(v, "save_predictions"),
    },
}
REQUIRED_ARGS = {"train_3seed": ("languages", "seeds"), "train_ext": ("languages",)}


def parse_job(raw) -> Job:
    if not isinstance(raw, dict):
        raise JobError("job file must contain a JSON object")
    unknown = sorted(set(raw) - {"id", "task", "args", "max_hours"})
    if unknown:
        raise JobError(f"unknown job fields: {unknown}")
    job_id = raw.get("id")
    if not isinstance(job_id, str) or not JOB_ID.match(job_id):
        raise JobError("id must look like 0001-short-name (4 digits, then lowercase letters, "
                       "digits or hyphens)")
    task = raw.get("task")
    if task not in TASKS:
        raise JobError(f"task must be one of {sorted(TASKS)}")
    max_hours = raw.get("max_hours")
    if (isinstance(max_hours, bool) or not isinstance(max_hours, (int, float))
            or not 0 < max_hours <= MAX_HOURS_CAP):
        raise JobError(f"max_hours must be a number above 0 and at most {MAX_HOURS_CAP:g}")
    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise JobError("args must be a JSON object")
    validators = TASKS[task]
    extra = sorted(set(args) - set(validators))
    if extra:
        raise JobError(f"options not allowed for {task}: {extra}; allowed: {sorted(validators)}")
    missing = [name for name in REQUIRED_ARGS.get(task, ()) if name not in args]
    if missing:
        raise JobError(f"{task} needs options: {missing}")
    checked = {name: validators[name](value) for name, value in args.items()}
    return Job(id=job_id, task=task, max_hours=float(max_hours), args=checked)


def build_argv(job: Job, cfg: Config) -> list[str]:
    """The exact command for a validated job. Paths live under cfg.work, never in the mailbox."""
    out = cfg.work / "out" / job.id
    scratch = cfg.work / "scratch" / job.id
    if job.task == "gpu_status":
        return [cfg.python, str(cfg.code / "scripts" / "gpu_runner.py"), "gpu-status"]
    script = {"train_3seed": "train_3seed_server.py", "train_ext": "train_ext_server.py"}[job.task]
    argv = [cfg.python, str(cfg.code / "scripts" / script),
            "--languages", ",".join(job.args["languages"]),
            "--output", str(out / "result.json"),
            "--work-dir", str(scratch)]
    if job.task == "train_3seed":
        argv += ["--seeds", ",".join(str(s) for s in job.args["seeds"])]
    if "epochs" in job.args:
        argv += ["--epochs", f"{job.args['epochs']:g}"]
    if job.args.get("save_predictions"):
        argv += ["--predictions-dir", str(out / "predictions")]
    if job.args.get("keep_checkpoint"):
        argv += ["--keep-checkpoint-dir", str(cfg.work / "checkpoints" / job.id)]
    return argv


# --------------------------------------------------------------------------- helpers


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(path.read_text(encoding="utf-8").strip() or "0")
            except (OSError, ValueError):
                holder = 0
            if pid_alive(holder):
                return False
            path.unlink(missing_ok=True)  # stale lock from a crashed tick
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        return True
    return False


def kill_tree(pid: int, grace_seconds: float) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False, capture_output=True)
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


def capped_copy(src: Path, dst: Path, cap: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        dst.write_text("", encoding="utf-8")
        return
    size = src.stat().st_size
    if size <= cap:
        shutil.copyfile(src, dst)
        return
    head = cap // 5
    with src.open("rb") as handle:
        first = handle.read(head)
        handle.seek(size - (cap - head))
        last = handle.read()
    dst.write_bytes(first + f"\n\n... [{size - cap} bytes cut from the middle] ...\n\n".encode()
                    + last)


def log_tail(path: Path, lines: int = 25) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 20_000))
        text = handle.read().decode("utf-8", errors="replace")
    return [line.rstrip() for line in text.splitlines()[-lines:]]


# --------------------------------------------------------------------------- mailbox


class Mailbox:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = cfg.mailbox

    def sync(self) -> None:
        git(self.root, "pull", "--rebase", "--quiet", "origin", self.cfg.mailbox_branch)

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

    def stop_requested(self) -> bool:
        return (self.root / "STOP").exists()

    def status(self, job_id: str) -> dict:
        path = self.root / "status" / f"{job_id}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def set_status(self, job_id: str, **fields) -> dict:
        current = self.status(job_id)
        current.update(fields, id=job_id, updated_at=now_iso())
        path = self.root / "status" / f"{job_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return current

    def pending(self) -> list[str]:
        jobs_dir = self.root / "jobs"
        ids = sorted(p.stem for p in jobs_dir.glob("*.json")) if jobs_dir.exists() else []
        return [i for i in ids if self.status(i).get("state") not in FINAL_STATES | {"running"}]

    def running(self) -> list[str]:
        status_dir = self.root / "status"
        if not status_dir.exists():
            return []
        return sorted(p.stem for p in status_dir.glob("*.json")
                      if self.status(p.stem).get("state") == "running")


# --------------------------------------------------------------------------- runner


def gpu_busy(cfg: Config) -> str | None:
    """Why GPU 1 can't take a job right now, or None if it's free. Fails safe: a probe
    that can't run counts as busy."""
    try:
        probe = subprocess.run(list(cfg.gpu_probe), check=False, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"GPU probe failed: {exc}"
    if probe.returncode != 0:
        return f"GPU probe failed: {probe.stderr.strip()[:200]}"
    used = None
    for line in probe.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == str(cfg.gpu_index):
            used = int(float(parts[1]))
    if used is None:
        return f"GPU {cfg.gpu_index} not found in probe output"
    if used > cfg.busy_mib:
        return f"GPU {cfg.gpu_index} already has {used} MiB in use"
    try:
        procs = subprocess.run(list(cfg.process_probe), check=False, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"process probe failed: {exc}"
    others = [line for line in procs.stdout.splitlines() if line.strip() and "pgrep" not in line]
    if procs.returncode == 0 and others:
        return f"a training script is already running: {others[0][:160]}"
    return None


def checkout_code(cfg: Config) -> str:
    git(cfg.code, "fetch", "--quiet", "origin", cfg.code_branch)
    git(cfg.code, "checkout", "--quiet", "--force", "--detach", "FETCH_HEAD")
    return git(cfg.code, "rev-parse", "HEAD")


def recover(cfg: Config, box: Mailbox) -> bool:
    """A job still marked running while we hold the lock lost its supervisor (reboot or crash)."""
    changed = False
    for job_id in box.running():
        pid = int(box.status(job_id).get("pid") or 0)
        if pid_alive(pid):
            kill_tree(pid, cfg.grace_seconds)
        box.set_status(job_id, state="interrupted", finished_at=now_iso(),
                       message="runner stopped while this job ran (reboot or crash); job killed")
        changed = True
    return changed


def collect_results(cfg: Config, box: Mailbox, job: Job) -> list[str]:
    out = cfg.work / "out" / job.id
    dest = box.root / "results" / job.id
    skipped = []
    if not out.exists():
        return skipped
    for src in sorted(p for p in out.rglob("*") if p.is_file()):
        if src.stat().st_size > RESULT_FILE_CAP_BYTES:
            skipped.append(f"{src.relative_to(out)} ({src.stat().st_size} bytes, kept on server)")
            continue
        target = dest / src.relative_to(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    return skipped


def script_error_count(cfg: Config, job: Job) -> int | None:
    result = cfg.work / "out" / job.id / "result.json"
    if not result.exists():
        return None
    try:
        return len(json.loads(result.read_text(encoding="utf-8")).get("errors") or {})
    except (ValueError, AttributeError):
        return None


def run_job(cfg: Config, box: Mailbox, job: Job, commit: str) -> str:
    log_path = cfg.work / "logs" / f"{job.id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Cron starts jobs with a bare environment; the training scripts print
    # accented text, so pin UTF-8 output rather than trust the locale.
    pythonpath = [str(cfg.code / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg.gpu_index), PYTHONUNBUFFERED="1",
               PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(pythonpath))
    argv = build_argv(job, cfg)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# job {job.id} | code {commit} | {now_iso()}\n# argv: {argv}\n\n")
        log.flush()
        kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                  else {"start_new_session": True})
        proc = subprocess.Popen(argv, cwd=cfg.code, env=env, stdout=log, stderr=subprocess.STDOUT,
                                **kwargs)
    box.set_status(job.id, state="running", started_at=now_iso(), pid=proc.pid, code_commit=commit,
                   task=job.task, args=job.args, max_hours=job.max_hours, message=None)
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
        if now >= next_sync:
            next_sync = now + cfg.sync_seconds
            try:
                box.sync()
            except RuntimeError as exc:
                print(f"[{now_iso()}] mailbox sync failed while supervising: {exc}", file=sys.stderr)
            if box.stop_requested() and proc.poll() is None:
                kill_tree(proc.pid, cfg.grace_seconds)
                ended_by = "stopped"
                break
        if now >= next_progress:
            next_progress = now + cfg.progress_seconds
            capped_copy(log_path, box.root / "logs" / f"{job.id}.log", cfg.log_cap_bytes)
            box.set_status(job.id, elapsed_minutes=round((now - started) / 60, 1),
                           log_tail=log_tail(log_path))
            try:
                box.publish(f"{job.id}: progress")
            except RuntimeError as exc:
                print(f"[{now_iso()}] progress push failed: {exc}", file=sys.stderr)
    proc.wait()

    state = ended_by or ("done" if proc.returncode == 0 else "failed")
    skipped = collect_results(cfg, box, job)
    capped_copy(log_path, box.root / "logs" / f"{job.id}.log", cfg.log_cap_bytes)
    box.set_status(job.id, state=state, finished_at=now_iso(), exit_code=proc.returncode,
                   elapsed_minutes=round((time.monotonic() - started) / 60, 1),
                   script_errors=script_error_count(cfg, job), results_not_copied=skipped,
                   log_tail=log_tail(log_path))
    box.publish(f"{job.id}: {state}")
    return state


def tick(cfg: Config) -> str:
    """One cron cycle. Returns a one-word outcome (also printed for cron.log)."""
    lock = cfg.work / "runner.lock"
    if not acquire_lock(lock):
        return "busy"
    try:
        box = Mailbox(cfg)
        box.sync()
        if recover(cfg, box):
            box.publish("runner: marked interrupted jobs")
        if box.stop_requested():
            return "stopped"
        pending = box.pending()
        if not pending:
            beat = box.root / "heartbeat.json"
            last = json.loads(beat.read_text(encoding="utf-8")).get("epoch", 0) if beat.exists() else 0
            if time.time() - last >= HEARTBEAT_EVERY_SECONDS:
                beat.write_text(json.dumps({"last_idle_tick": now_iso(), "epoch": int(time.time())})
                                + "\n", encoding="utf-8")
                box.publish("runner: heartbeat")
            return "idle"
        job_id = pending[0]
        job_path = box.root / "jobs" / f"{job_id}.json"
        try:
            job = parse_job(json.loads(job_path.read_text(encoding="utf-8")))
            if job.id != job_id:
                raise JobError(f"id inside the file ({job.id}) must match the file name ({job_id})")
        except (JobError, ValueError) as exc:
            box.set_status(job_id, state="rejected", finished_at=now_iso(), message=str(exc))
            box.publish(f"{job_id}: rejected")
            return "rejected"
        reason = gpu_busy(cfg)
        if reason:
            current = box.status(job_id)
            if current.get("state") != "waiting" or current.get("message") != reason:
                box.set_status(job_id, state="waiting", message=reason)
                box.publish(f"{job_id}: waiting")
            return "waiting"
        commit = checkout_code(cfg)
        return run_job(cfg, box, job, commit)
    finally:
        lock.unlink(missing_ok=True)


def gpu_status() -> int:
    print(f"time: {now_iso()}")
    print(f"python: {sys.version.split()[0]}  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    smi = shutil.which("nvidia-smi")
    if smi:
        print(subprocess.run([smi], check=False, capture_output=True, text=True).stdout)
    try:
        import torch
    except ImportError as exc:
        print(f"torch: not importable ({exc})")
        return 1
    print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"visible device 0: {torch.cuda.get_device_name(0)}")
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
            job = parse_job(json.loads(args.job_file.read_text(encoding="utf-8")))
        except (JobError, ValueError) as exc:
            print(f"REJECTED: {exc}")
            return 1
        if job.id != args.job_file.stem:
            print(f"REJECTED: id {job.id} must match the file name {args.job_file.stem}")
            return 1
        print(f"OK: {job.id} -> {job.task} {json.dumps(job.args)} (max {job.max_hours:g} h)")
        return 0
    return gpu_status()


if __name__ == "__main__":
    sys.exit(main())
