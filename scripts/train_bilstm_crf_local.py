"""Multi-seed BiLSTM-CRF baseline on a local CPU (issues #18 and #15).

`scripts/kaggle/bilstm_crf_baseline/` only runs inside a Kaggle kernel and trains seed 42 for
`ibo`/`yor`. This runner trains any AfriADR languages and seeds on the local machine, writes the
results JSON after every run so an interrupted batch resumes where it stopped, and keeps each
run's per-sentence predictions outside the repository (they reproduce test-set text, which this
project does not redistribute).

Scores use the same path as `evaluate_bilstm_crf`: `predict_bilstm_crf` then `evaluate_all`.

Usage (from the repo root, project venv active):
    python scripts/train_bilstm_crf_local.py --langs ibo,yor --seeds 43,44 \
        --output results/bilstm_crf_baseline_3seed.json --predictions-dir ../afrinorm_local_runs/bilstm
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from afrinorm.baselines.bilstm_crf import predict_bilstm_crf, train_bilstm_crf
from afrinorm.data.afriadr import LANGUAGES, load_split
from afrinorm.eval.metrics import evaluate_all

DEFAULT_EPOCHS = 8  # matches results/bilstm_crf_baseline.json


def aggregate(runs: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Mean and sample standard deviation of each score across the seeds in `runs`."""
    per_metric: dict[str, list[float]] = {}
    for run in runs.values():
        for metric, value in run["scores"].items():
            per_metric.setdefault(metric, []).append(value)
    return {
        metric: {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n_seeds": len(values),
        }
        for metric, values in per_metric.items()
    }


def _git_state() -> dict[str, str | bool]:
    """HEAD commit and whether tracked files differ from it. Untracked files (such as this
    runner's own new results JSON) do not count, so a clean checkout reads as clean."""
    root = Path(__file__).parent.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": True}
    return {"commit": commit, "dirty": dirty}


def _write(output: Path, result: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--langs", required=True, help="Comma-separated AfriADR language codes.")
    parser.add_argument("--seeds", required=True, help="Comma-separated integer seeds.")
    parser.add_argument("--output", required=True, help="Results JSON; existing runs are kept and skipped.")
    parser.add_argument("--predictions-dir", required=True, help="Where per-sentence predictions go.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Smoke tests only.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Smoke tests only.")
    args = parser.parse_args()

    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    unknown = [lang for lang in langs if lang not in LANGUAGES]
    if unknown:
        parser.error(f"unknown languages {unknown}; choose from {LANGUAGES}")

    output = Path(args.output)
    predictions_dir = Path(args.predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"runs": {}}

    import torch

    git_state = _git_state()
    result["_meta"] = {
        "script": "scripts/train_bilstm_crf_local.py",
        "run_environment": f"local CPU ({platform.processor() or platform.machine()})",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "epochs": args.epochs,
        "split_scored": "test",
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "git": git_state,
        "note": "Per-sentence predictions are kept outside the repository; see --predictions-dir.",
    }

    for lang in langs:
        for seed in seeds:
            lang_runs = result["runs"].setdefault(lang, {})
            if str(seed) in lang_runs:
                print(f"{lang} seed {seed}: already in {output}, skipping", flush=True)
                continue
            train_examples = load_split(lang, "train")[: args.max_train_samples]
            test_examples = load_split(lang, "test")[: args.max_test_samples]
            print(f"{lang} seed {seed}: training on {len(train_examples)} examples ...", flush=True)
            start = time.time()
            trained = train_bilstm_crf(
                lang, train_examples=train_examples, epochs=args.epochs, seed=seed
            )
            hyps = predict_bilstm_crf(
                trained.model,
                trained.char_vocab,
                trained.label_vocab,
                [example.text for example in test_examples],
            )
            scores = evaluate_all([example.target for example in test_examples], hyps)
            elapsed = time.time() - start

            pred_path = predictions_dir / f"{lang}_seed{seed}.jsonl"
            with pred_path.open("w", encoding="utf-8") as handle:
                for index, hyp in enumerate(hyps):
                    handle.write(json.dumps({"index": index, "hypothesis": hyp}, ensure_ascii=False) + "\n")

            lang_runs[str(seed)] = {
                "seed": seed,
                "n_train": len(train_examples),
                "n_test": len(test_examples),
                "wall_clock_seconds": elapsed,
                "git_commit": git_state["commit"],
                "git_dirty": git_state["dirty"],
                "scores": scores,
            }
            result["aggregated"] = {lang_: aggregate(runs) for lang_, runs in result["runs"].items()}
            _write(output, result)
            print(f"{lang} seed {seed}: DER {scores['der']:.4f}, {elapsed / 60:.1f} min", flush=True)

    result["aggregated"] = {lang_: aggregate(runs) for lang_, runs in result["runs"].items()}
    _write(output, result)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
