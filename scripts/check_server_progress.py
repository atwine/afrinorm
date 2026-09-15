"""Quick status check for a scripts/train_3seed_server.py run started with
nohup -- meant to be run right after logging back into the GPU server, to
answer "how far did this get" without having to remember log paths or grep
patterns.

Usage:
    python scripts/check_server_progress.py --log ~/train.log --output results/train_3seed_server/rest.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

SEED_HEADER_RE = re.compile(r"--- (\w+), seed=(\d+) ---")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="Path to the nohup log file.")
    parser.add_argument("--output", default=None, help="Path to the results JSON (optional).")
    parser.add_argument("--tail", type=int, default=15, help="Log lines to show (default: 15).")
    args = parser.parse_args()

    print("=" * 60)
    print("Is the training process still running?")
    print("=" * 60)
    proc = subprocess.run(
        ["pgrep", "-fa", "train_3seed_server.py"], capture_output=True, text=True, check=False
    )
    if proc.stdout.strip():
        print(proc.stdout.strip())
    else:
        print("NOT RUNNING (finished, crashed, or never started -- check the log below).")

    log_path = Path(args.log).expanduser()
    print("\n" + "=" * 60)
    print(f"Currently on (from {log_path.name}):")
    print("=" * 60)
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        matches = SEED_HEADER_RE.findall(text)
        if matches:
            lang, seed = matches[-1]
            print(f"  {lang}, seed={seed}")
        else:
            print("  (no language/seed header seen yet -- still loading data or installing)")

        print(f"\nLast {args.tail} log lines:")
        for line in text.splitlines()[-args.tail:]:
            print(f"  {line}")
    else:
        print(f"  Log file not found: {log_path}")

    if args.output:
        output_path = Path(args.output).expanduser()
        print("\n" + "=" * 60)
        print(f"Completed so far (from {output_path.name}):")
        print("=" * 60)
        if output_path.exists():
            data = json.loads(output_path.read_text(encoding="utf-8"))
            summary = data.get("summary", {})
            errors = data.get("errors", {})
            if not summary:
                print("  (empty -- no language has written results yet)")
            for lang, lang_data in summary.items():
                seeds_done = list(lang_data.get("seeds", {}).keys())
                seeds_requested = lang_data.get("seeds_requested", [])
                print(f"  {lang}: {len(seeds_done)}/{len(seeds_requested)} seeds done {seeds_done}")
                if "aggregated" in lang_data:
                    cer = lang_data["aggregated"].get("cer", {})
                    der = lang_data["aggregated"].get("der", {})
                    print(f"    (partial aggregate so far -- cer mean={cer.get('mean', 'n/a'):.4f} "
                          f"der mean={der.get('mean', 'n/a'):.4f})" if cer and der else "")
            if errors:
                print(f"  ERRORS recorded: {list(errors.keys())}")
        else:
            print(f"  Output file not found yet: {output_path}")


if __name__ == "__main__":
    main()
