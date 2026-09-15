"""Shared write/cleanup helper for scripts/train_3seed_server.py and
scripts/train_ext_server.py -- factored out after a code review finding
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
