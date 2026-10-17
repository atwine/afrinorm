"""Shared helpers for scripts/train_3seed_server.py and
scripts/train_ext_server.py: results writing and checkpoint cleanup, plus
saving per-sentence predictions and keeping checkpoints when asked.

The write/cleanup helper was factored out after a code review finding
(development..feature/t9-server-training) caught the exact same bug
independently reintroduced in both scripts: a trained checkpoint got deleted
even when the failure that got caught happened during *scoring* (after
training already succeeded), because the delete was gated only on
`checkpoint_dir is not None`, not on whether this iteration actually
succeeded. One shared function means the fix only has to be correct once.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def write_results_and_cleanup(
    output_path: Path,
    summary: dict,
    errors: dict,
    checkpoint_dir: Path | None,
    succeeded: bool,
) -> None:
    """Write `{summary, errors}` to `output_path`, then delete
    `checkpoint_dir` -- but ONLY if `succeeded` is True. A checkpoint from a
    seed/language whose scoring step failed (train_byt5 succeeded, but
    generate_predictions/evaluate_all afterward raised) is deliberately kept
    on disk: it represents real, possibly hours-long GPU work, and deleting
    it would make a scoring-only failure unrecoverable without a full
    retrain. Only a checkpoint that was actually scored and safely written
    is redundant to keep.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"    Wrote (updated) {output_path}")

    if checkpoint_dir is not None:
        if succeeded:
            shutil.rmtree(checkpoint_dir, ignore_errors=True)
            print(f"    Removed {checkpoint_dir} (scored and safely written).")
        else:
            print(f"    Kept {checkpoint_dir} (training succeeded but scoring failed -- "
                  f"not deleted, so it can be re-scored without a full retrain).")


def predict_and_score(
    model, tokenizer, texts: list[str], refs: list[str], predictions_dir: Path | None,
    name: str, unprojected_key: str,
) -> tuple[list[str], dict, dict]:
    """The test-set step both server scripts share: `(hyps, scores, extra)`. Without
    `predictions_dir` this is exactly the old path (generate_predictions, then score).
    With it, one decode also yields the unprojected output, scored under
    `unprojected_key`, and every sentence is saved; `extra` carries those additions."""
    from afrinorm.eval.metrics import evaluate_all
    from afrinorm.models.byt5 import generate_predictions

    if predictions_dir is None:
        hyps = generate_predictions(model, tokenizer, texts)
        return hyps, evaluate_all(refs, hyps), {}
    hyps, raw = predict_with_and_without_projection(model, tokenizer, texts)
    extra = {
        unprojected_key: evaluate_all(refs, raw),
        "predictions_file": str(save_predictions(predictions_dir, name, texts, refs, hyps, raw)),
    }
    return hyps, evaluate_all(refs, hyps), extra


def predict_with_and_without_projection(
    model, tokenizer, texts: list[str],
) -> tuple[list[str], list[str]]:
    """One decode, two views of it: `(projected, raw)`. `projected` is exactly what
    `generate_predictions(model, tokenizer, texts)` returns by default -- that
    function decodes, then applies `project_to_skeleton` per sentence -- so
    scoring `projected` reproduces the default path. `raw` is the model's own
    output before projection, for the projection on/off comparison (#21),
    without paying for a second decode."""
    from afrinorm.models.byt5 import generate_predictions, project_to_skeleton

    raw = generate_predictions(model, tokenizer, texts, enforce_skeleton=False)
    projected = [project_to_skeleton(text, out) for text, out in zip(texts, raw, strict=True)]
    return projected, raw


def save_predictions(
    predictions_dir: Path, name: str, texts: list[str], refs: list[str],
    projected: list[str], raw: list[str],
) -> Path:
    """Write one JSON line per test sentence to `<predictions_dir>/<name>.jsonl`
    (input, reference, scored hypothesis, hypothesis before projection), for
    the error analysis (#20) and projection on/off scoring (#21)."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    path = predictions_dir / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in zip(texts, refs, projected, raw, strict=True):
            handle.write(json.dumps(dict(zip(
                ("input", "reference", "hypothesis", "hypothesis_unprojected"), row
            )), ensure_ascii=False) + "\n")
    print(f"    Saved {len(texts)} predictions to {path}")
    return path


def keep_checkpoint(checkpoint_dir: Path, keep_root: Path, name: str) -> Path:
    """Move a scored checkpoint out of the scratch dir to `<keep_root>/<name>`,
    so the post-scoring cleanup no longer deletes it (#26: publishable
    checkpoints). Returns where it now lives."""
    destination = keep_root / name
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; not overwriting a kept checkpoint")
    keep_root.mkdir(parents=True, exist_ok=True)
    shutil.move(str(checkpoint_dir), str(destination))
    print(f"    Kept checkpoint at {destination}")
    return destination
