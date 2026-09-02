"""Push a Kaggle kernel, poll until it finishes, and pull its output back.

Generic -- works for the smoke test today and the real Phase 1 training
kernel later, since both are just a directory containing kernel-metadata.json
+ a script. This is the "batch job" workflow: no browser tab needed after
the one-time kernel settings are confirmed on Kaggle's side.

Usage:
    python scripts/kaggle/run_kernel.py scripts/kaggle/smoke_test

Polls every 20s. Kaggle sessions can run for hours, so this can too --
run it in the background if you don't want to wait at the terminal.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"Command failed: {' '.join(cmd)}")
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_dir", type=Path, help="Directory with kernel-metadata.json")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--timeout-minutes", type=int, default=120)
    args = parser.parse_args()

    metadata_path = args.kernel_dir / "kernel-metadata.json"
    if not metadata_path.exists():
        raise SystemExit(f"No kernel-metadata.json in {args.kernel_dir}")
    kernel_id = json.loads(metadata_path.read_text())["id"]

    print(f"Pushing kernel {kernel_id} from {args.kernel_dir} ...")
    run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(args.kernel_dir)])

    print("Polling for completion ...")
    deadline = time.time() + args.timeout_minutes * 60
    status = None
    while time.time() < deadline:
        out = run([sys.executable, "-m", "kaggle", "kernels", "status", kernel_id])
        status = out.strip()
        print(f"  {status}")
        if "complete" in status.lower() or "error" in status.lower():
            break
        time.sleep(args.poll_seconds)
    else:
        raise SystemExit(f"Timed out after {args.timeout_minutes} minutes. Last status: {status}")

    out_dir = args.kernel_dir / "output"
    out_dir.mkdir(exist_ok=True)
    print(f"Pulling output to {out_dir} ...")
    run([sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)])
    print(f"Done. See {out_dir} for logs and any files the kernel wrote.")


if __name__ == "__main__":
    main()
