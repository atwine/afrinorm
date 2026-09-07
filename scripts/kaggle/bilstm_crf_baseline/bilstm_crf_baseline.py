"""Train the two-language BiLSTM-CRF comparison baseline on Kaggle.

This is a fallback for Claude to run only if the local CPU smoke test is too
slow. It deliberately does not push itself to Kaggle or download checkpoints.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _install_attached_package() -> None:
    candidates = [
        path for path in Path("/kaggle/input").rglob("pyproject.toml") if path.parent.name != "src"
    ]
    if not candidates:
        raise FileNotFoundError("afrinorm-code dataset not found under /kaggle/input")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{candidates[0].parent}[baselines]"],
        check=True,
    )


def main() -> None:
    _install_attached_package()
    from afrinorm.baselines.bilstm_crf import evaluate_bilstm_crf, train_bilstm_crf
    from afrinorm.data.afriadr import load_split

    results: dict[str, dict[str, float]] = {}
    for lang in ("ibo", "yor"):
        print(f"Training BiLSTM-CRF baseline for {lang} ...", flush=True)
        trained = train_bilstm_crf(lang)
        test_examples = load_split(lang, "test")
        scores = evaluate_bilstm_crf(trained, test_examples)
        results[lang] = scores
        print(json.dumps({"lang": lang, **scores}, ensure_ascii=False), flush=True)

    output_path = Path("/kaggle/working/bilstm_crf_results.json")
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
