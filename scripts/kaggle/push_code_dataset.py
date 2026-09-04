"""Package afrinorm's code as a private Kaggle Dataset and push it.

This is how a Kaggle kernel gets access to our code without ever needing a
GitHub credential on Kaggle's side: the kaggle.json API key already
authenticated on THIS machine (in ~/.kaggle/, never in this repo) pushes a
plain zip of source files as a private dataset. The kernel then reads it from
/kaggle/input/<dataset-slug>/ at runtime.

Run from the repo root with the project venv active:
    python scripts/kaggle/push_code_dataset.py

Re-run any time the code changes -- it detects whether the dataset already
exists and creates vs. versions accordingly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
DATASET_SLUG = "afrinorm-code"  # -> kaggle.com/<username>/afrinorm-code

# What actually needs to exist on Kaggle to run training: the package itself,
# its configs, and the metadata Kaggle/pip need to install it. Deliberately
# excludes docs/, tests/, .venv/, data caches -- keeps the upload small and
# avoids ever pushing anything from /data (see .gitignore) or credentials.
INCLUDE_PATHS = [
    "src",
    "configs",
    "pyproject.toml",
    "README.md",
]


def get_kaggle_username() -> str:
    result = subprocess.run(
        [sys.executable, "-m", "kaggle", "config", "view"],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in result.stdout.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(
        "Could not read Kaggle username from `kaggle config view`. "
        "Is ~/.kaggle/kaggle.json present and valid?"
    )


def dataset_exists(username: str) -> bool:
    """`kaggle datasets list -m` paginates (20 per page by default) with no
    guarantee a specific dataset appears on page 1 -- confirmed the hard way:
    it silently missed a dataset that existed, causing `create` to be retried
    against an already-existing title. Querying the specific ref directly via
    `datasets metadata` is a real existence check: exit 0 if it exists, a
    non-zero exit (e.g. 403) if it doesn't.
    """
    with tempfile.TemporaryDirectory(prefix="afrinorm_kaggle_check_") as tmp:
        result = subprocess.run(
            [
                sys.executable, "-m", "kaggle", "datasets", "metadata",
                f"{username}/{DATASET_SLUG}", "-p", tmp,
            ],
            check=False,  # non-zero exit here means "doesn't exist", not a real failure
            capture_output=True,
            text=True,
        )
        return result.returncode == 0


def main() -> None:
    username = get_kaggle_username()
    print(f"Kaggle user: {username}")

    with tempfile.TemporaryDirectory(prefix="afrinorm_kaggle_") as tmp:
        staging = Path(tmp)
        for rel_path in INCLUDE_PATHS:
            src = REPO_ROOT / rel_path
            dst = staging / rel_path
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        metadata = {
            "title": "AfriNorm code",
            "id": f"{username}/{DATASET_SLUG}",
            "licenses": [{"name": "other"}],
        }
        (staging / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        print(f"Staged files: {sorted(p.relative_to(staging) for p in staging.rglob('*') if p.is_file())}")

        if dataset_exists(username):
            print("Dataset exists -- pushing a new version.")
            cmd = [
                sys.executable, "-m", "kaggle", "datasets", "version",
                "-p", str(staging),
                "-m", "Update from afrinorm repo (scripts/kaggle/push_code_dataset.py)",
                "--dir-mode", "zip",
            ]
        else:
            print("Dataset does not exist yet -- creating it (private).")
            cmd = [
                sys.executable, "-m", "kaggle", "datasets", "create",
                "-p", str(staging),
                "--dir-mode", "zip",
            ]

        subprocess.run(cmd, check=True)

    print(f"\nDone. Dataset available on Kaggle at: {username}/{DATASET_SLUG}")
    print("A kernel using it should list dataset_sources: "
          f'["{username}/{DATASET_SLUG}"] in kernel-metadata.json.')


if __name__ == "__main__":
    main()
