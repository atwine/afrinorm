"""Calibration check: does AfriNorm's own eval harness reproduce a number
another team already published? See docs/design.html Phase 0: "validate [the
harness] by reproducing a published number ... within a small tolerance
before writing a single new line of training code" -- that validation was
deferred, this closes the loop. See GitHub issue #5, item 3.

**IMPORTANT METHODOLOGY CORRECTION, found while researching this task (not
inherited from the task brief -- verified independently from primary sources
before writing a line of this script):**

The task brief, as originally written, assumed Ayoola & Olukanmi (2026) fine-
tuned their own `mT5_base_yoruba_adr` model and asked this script to
replicate that training run. Directly checking the actual model behind that
name shows this premise is wrong:

  - The paper's own abstract (verified against two independent sources --
    the DOI resolver at https://doi.org/10.3390/app16126195 and a library-
    catalog abstract mirror, both quoting the same text) says: "four models
    found were studied to explore their performances ... the 2018 Volta
    Baseline, the mT5_base_yoruba_adr, GPT-5.2 and Gemini 3.1 Pro" -- i.e.
    this is a survey/evaluation of pre-existing models, not new training.
  - "mT5_base_yoruba_adr" is an exact, literal match for the public
    HuggingFace checkpoint `Davlan/mT5_base_yoruba_adr` (confirmed via its
    model card: https://huggingface.co/Davlan/mT5_base_yoruba_adr). That
    checkpoint was fine-tuned on JW300 + Menyo-20k by Alabi & Adelani, and
    its model card cites two much earlier papers (arXiv:2003.10564,
    arXiv:2103.08647) -- neither is the YAD paper (arXiv:2412.20218) and
    neither is Ayoola & Olukanmi (2026). It was never fine-tuned on YAD's own
    train split at all.

So there is nothing to train here, and no training hyperparameters to
approximate. Reproducing this number correctly means: (1) load the exact
same pre-existing checkpoint, (2) run it on the exact same test data and
diacritic-removal condition, (3) score with AfriNorm's harness, (4) compare.
Training a *new* mT5-base from scratch on guessed hyperparameters, as the
original brief proposed, would conflate two different questions -- "is
AfriNorm's harness calibrated?" and "did this script's from-scratch training
run produce a model as good as theirs?" -- and defeat the point of a
calibration check. This also makes the run dramatically cheaper: inference
over 3,330 sentences, no training loop, no GPU-hours budget to speak of.

**Dataset correction (same finding independently re-derived here as the one
`docs/design.html`'s dataset table needed -- see afrinorm.data.yad's module
docstring for the full comparison):** the real YAD benchmark lives at
https://github.com/ajesujoba/YAD, not Niger-Volta-LTI/yoruba-adr (a separate,
older 2018 project -- the source of the "2018 Volta Baseline" the same paper
also evaluates, not of the YAD test set).

**Real published numbers being reproduced** (mT5_base_yoruba_adr, "the
complete diacritic removal condition of the YAD test set", from the paper's
own Table 4 -- confirmed directly, see handoff/TASKS.md's T8c-devin row and
review history for how MDPI's direct-fetch block was worked around): CER
34.85%, WER 18.34%, DER 43.37%, WDER 18.33%, BLEU 0.6872, ChrF 0.8436.
BLEU/ChrF are on a 0-1 scale in the paper; AfriNorm's `evaluate_all` reports
both on sacrebleu's native 0-100 scale, so PUBLISHED_RESULTS below stores
the already-converted (x100) values with an explicit comment, rather than
converting silently at comparison time where a reviewer could miss it.

**Known metric-definition risk, disclosed rather than papered over (task
brief item 1: "note the discrepancy explicitly ... rather than silently
picking whichever value looks closest"):** the paper's exact DER/WER/CER/
BLEU formula definitions (as opposed to the headline Table 4 numbers
themselves, which are directly confirmed) were not independently re-derived
line-by-line here. Two concrete, documented sources of possible divergence:
  - DER has no single standardized formula across this literature. AfriNorm's
    own DER (see afrinorm.eval.metrics module docstring) isolates diacritic-
    bearing character POSITIONS specifically. A closely related paper in the
    same benchmark space (Toyin, Magdy & Aldarmaki, 2026, LREC -- already
    cited in docs/design.html) instead defines DER as "proportional to CER
    when the underlying characters are unchanged", a different formulation.
    Whether Ayoola & Olukanmi's own DER matches AfriNorm's is NOT confirmed.
  - BLEU/ChrF: AfriNorm's compute_bleu/compute_chrf use sacrebleu's default
    tokenizer. The original YAD paper (arXiv:2412.20218, footnote 3) states
    it used sacrebleu's "intl" tokenizer for BLEU -- if Ayoola & Olukanmi
    (2026) followed the same convention (not confirmed either way), that's a
    real, concrete source of BLEU divergence unrelated to any bug.
  CER/WER (via `jiwer`) are comparatively the most standardized of the six
  metrics and the lowest-risk legs of this comparison.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# The pre-existing, publicly released checkpoint Ayoola & Olukanmi (2026)
# evaluated -- NOT trained by this script. See module docstring.
MODEL_NAME = "Davlan/mT5_base_yoruba_adr"

# mT5 is a SentencePiece subword model, not byte-level like AfriNorm's own
# ByT5 default -- DEFAULT_MAX_LENGTH=512 in afrinorm.models.byt5 is a byte
# budget and not the right scale here. YAD sentences are short (comparable to
# MENYO-20k sentence-level text); 128 subword tokens is a generous bound for
# that with real headroom, but this is a reasonable-default assumption, NOT
# confirmed against the paper's own generation settings (undocumented in the
# abstract, and the full methodology section was inaccessible -- see above).
MAX_LENGTH = 128

# The "complete diacritic removal condition" the paper states it evaluated on.
DIACRITIC_CONDITION = "no_diac"

# Published mT5_base_yoruba_adr numbers, Ayoola & Olukanmi (2026), Table 4,
# "the complete diacritic removal condition of the YAD test set".
# BLEU/ChrF converted from the paper's 0-1 scale to AfriNorm's 0-100 scale
# (sacrebleu's native scale) HERE, explicitly, once -- not silently at
# comparison time.
PUBLISHED_RESULTS = {
    "cer": 0.3485,
    "wer": 0.1834,
    "der": 0.4337,
    "wder": 0.1833,
    "bleu": 0.6872 * 100,  # 68.72 -- paper reports 0.6872 on a 0-1 scale
    "chrf": 0.8436 * 100,  # 84.36 -- paper reports 0.8436 on a 0-1 scale
}

# +/-10% relative: loose enough that ordinary, legitimate implementation
# differences (tokenizer choice, exact DER formula, casing/punctuation
# handling -- all real and disclosed above, none of them bugs) don't trip a
# false "harness is broken" alarm, but tight enough to catch what a real bug
# would look like (a doubled/halved error rate, a scale error, a sign
# inversion). This is the same bar the task brief itself proposed as a
# reasonable starting point.
TOLERANCE = 0.10


CHUNK_SIZE = 160  # 10 internal generate_predictions batches (batch_size=16 default) --
# a checkpoint write every ~10 batches, not so frequent it dominates runtime overhead,
# not so rare that a crash near the end loses a large amount of already-done inference.


def load_checkpoint(checkpoint_path: Path) -> dict[int, str]:
    """Load already-generated {index: hypothesis} pairs from a checkpoint file, if one
    exists. Real-time lesson from this project's history (T8b, see handoff/TASKS.md):
    a long-running generation/API job that only writes output at the very end throws
    away everything already computed if it's interrupted -- confirmed the hard way once
    already on a different script. This checkpoints inference itself, not just paid API
    calls, because CPU time lost to an interruption is a real cost too, just not a
    monetary one.
    """
    if not checkpoint_path.exists():
        return {}
    completed: dict[int, str] = {}
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            completed[row["index"]] = row["hypothesis"]
    return completed


def generate_predictions_checkpointed(
    model,
    tokenizer,
    texts: list[str],
    checkpoint_path: Path,
    max_length: int,
    chunk_size: int = CHUNK_SIZE,
) -> list[str]:
    """Generate predictions for `texts` in chunks, writing each chunk's results to
    `checkpoint_path` immediately (one JSON line per sentence) before moving to the
    next chunk. Resumes automatically: any indices already present in the checkpoint
    file are skipped rather than regenerated, so an interrupted run picks up where it
    left off instead of starting over.
    """
    from afrinorm.models.byt5 import generate_predictions

    already_done = load_checkpoint(checkpoint_path)
    if already_done:
        print(f"  Resuming from checkpoint: {len(already_done)}/{len(texts)} already generated.")
    # Unconditional: a fresh run (no prior checkpoint) still needs this directory to
    # exist before opening checkpoint_path for append below -- code review finding,
    # this was previously gated behind `if already_done`, so a genuinely fresh run
    # into a not-yet-created directory raised FileNotFoundError.
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    hypotheses: list[str] = [""] * len(texts)
    pending_indices: list[int] = []
    pending_texts: list[str] = []
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
        for i, text in enumerate(texts):
            if i in already_done:
                hypotheses[i] = already_done[i]
                continue
            pending_indices.append(i)
            pending_texts.append(text)
            if len(pending_texts) < chunk_size and i < len(texts) - 1:
                continue
            chunk_hyps = generate_predictions(
                model, tokenizer, pending_texts,
                max_length=max_length, no_repeat_ngram_size=0, enforce_skeleton=False,
            )
            for index, hyp in zip(pending_indices, chunk_hyps, strict=True):
                hypotheses[index] = hyp
                checkpoint_file.write(
                    json.dumps({"index": index, "hypothesis": hyp}, ensure_ascii=False) + "\n"
                )
            checkpoint_file.flush()
            print(f"  {min(i + 1, len(texts))}/{len(texts)} sentences generated", flush=True)
            pending_indices, pending_texts = [], []
    return hypotheses


def is_within_tolerance(actual: float, published: float, tolerance: float = TOLERANCE) -> bool:
    """Pure function: is `actual` within `tolerance` relative distance of
    `published`? Multiplying rather than dividing avoids a division-by-zero
    branch for a published value of exactly 0.0 (none of the six metrics
    here are ever 0, but this keeps the function total rather than partial).
    """
    return abs(actual - published) <= tolerance * abs(published)


def compare_to_published(afrinorm_scores: dict) -> dict:
    """Build the per-metric comparison table: delta, relative difference, and
    whether it falls within TOLERANCE -- pure function over two score dicts,
    no network/model dependency, so it's testable without a real run.
    """
    comparison = {}
    for metric, published in PUBLISHED_RESULTS.items():
        actual = afrinorm_scores[metric]
        delta = actual - published
        relative_diff = (delta / published) if published else None
        comparison[metric] = {
            "afrinorm": actual,
            "published": published,
            "delta": delta,
            "relative_diff": relative_diff,
            "within_tolerance": is_within_tolerance(actual, published),
        }
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration check on the YAD test set.")
    parser.add_argument(
        "--work-dir", default="/kaggle/working",
        help="Where the per-sentence checkpoint and results JSON go (default: Kaggle's).",
    )
    parser.add_argument("--max-test-samples", type=int, default=None, help="Smoke tests only.")
    args = parser.parse_args()
    work_dir = Path(args.work_dir)
    start = time.time()

    print("=" * 60)
    print("AfriNorm: calibration check against Ayoola & Olukanmi (2026)'s")
    print("published mT5_base_yoruba_adr number on YAD")
    print("=" * 60)

    input_root = Path("/kaggle/input")
    if input_root.exists():
        print("\nLocating and installing afrinorm from the attached code dataset ...")
        candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
        if not candidates:
            print("FAIL: afrinorm-code dataset not found under /kaggle/input.")
            sys.exit(1)
        dataset_dir = candidates[0].parent
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)], check=True)
        print("OK: package installed.")
    else:
        print("\nNot on Kaggle: using this checkout's src/.")
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

    from afrinorm.data.yad import load_split
    from afrinorm.eval.metrics import compute_truncation_rate, evaluate_all
    from afrinorm.models.byt5 import load_model_and_tokenizer

    print(f"\nLoading the pre-existing checkpoint {MODEL_NAME!r} "
          f"(NOT training a new one -- see module docstring) ...")
    # use_fast=False: this checkpoint's fast-tokenizer conversion is broken --
    # transformers misidentifies its SentencePiece spiece.model as a tiktoken BPE
    # file. Confirmed while reviewing this task; see load_model_and_tokenizer's
    # docstring in afrinorm/models/byt5.py.
    model, tokenizer = load_model_and_tokenizer(MODEL_NAME, use_fast=False)
    import torch  # local import: only needed for the .to("cuda") check below

    if torch.cuda.is_available():
        model = model.to("cuda")

    print(f"\nLoading YAD test split, diacritic_condition={DIACRITIC_CONDITION!r} ...")
    test_examples = load_split("test", diacritic_condition=DIACRITIC_CONDITION)[: args.max_test_samples]
    print(f"  n_test={len(test_examples)} (paper's Table 2 reports 3,330 for the YAD test split)")
    refs = [ex.target for ex in test_examples]
    texts = [ex.text for ex in test_examples]

    print(f"\nGenerating predictions with max_length={MAX_LENGTH} "
          f"(subword tokens; mT5 uses SentencePiece, not byte-level) ...")
    # enforce_skeleton=False: skeleton-preserving projection (T4) is an
    # AfriNorm-specific post-processing step invented for AfriNorm's OWN
    # ByT5 outputs. Applying it to an external checkpoint's raw generation
    # would change what's being measured away from what the paper actually
    # scored (a plain model.generate() call), undermining this exact
    # calibration check. no_repeat_ngram_size=0 (the corrected library
    # default) is kept as-is: there's no evidence Ayoola & Olukanmi applied
    # any n-gram repetition constraint, so the unconstrained default is the
    # closer match to a plausible plain `model.generate()` call.
    checkpoint_path = work_dir / "reproduce_ayoola_yad_checkpoint.jsonl"
    hyps = generate_predictions_checkpointed(
        model, tokenizer, texts, checkpoint_path, max_length=MAX_LENGTH,
    )

    print("\nScoring with afrinorm.eval.metrics.evaluate_all ...")
    afrinorm_scores = evaluate_all(refs, hyps)
    fraction_truncated = compute_truncation_rate(refs, hyps)
    for metric, value in afrinorm_scores.items():
        print(f"  {metric}: {value:.4f}")
    print(f"  fraction_truncated_under_60pct: {fraction_truncated:.4f}")

    print("\nComparing against the published number ...")
    comparison = compare_to_published(afrinorm_scores)
    n_within_tolerance = sum(1 for c in comparison.values() if c["within_tolerance"])
    for metric, c in comparison.items():
        status = "OK" if c["within_tolerance"] else "OUTSIDE TOLERANCE"
        rel = f"{100 * c['relative_diff']:+.1f}%" if c["relative_diff"] is not None else "n/a"
        print(f"  {metric}: afrinorm={c['afrinorm']:.4f}  published={c['published']:.4f}  "
              f"relative_diff={rel}  [{status}]")
    print(f"\n{n_within_tolerance}/{len(comparison)} metrics within +/-{TOLERANCE:.0%} "
          f"of the published number.")

    result = {
        "model_name": MODEL_NAME,
        "model_provenance": (
            "Pre-existing checkpoint fine-tuned by Alabi & Adelani on JW300 + "
            "Menyo-20k (not trained by this script, not trained on YAD's own "
            "train split -- see module docstring for the full methodology "
            "correction this script is built on)."
        ),
        "dataset": "https://github.com/ajesujoba/YAD (NOT Niger-Volta-LTI/yoruba-adr)",
        "split": "test",
        "diacritic_condition": DIACRITIC_CONDITION,
        "n_test": len(test_examples),
        "elapsed_minutes": (time.time() - start) / 60,
        "max_length": MAX_LENGTH,
        "enforce_skeleton": False,
        "no_repeat_ngram_size": 0,
        "afrinorm_scores": afrinorm_scores,
        "fraction_truncated_under_60pct": fraction_truncated,
        "published_source": (
            "Ayoola, J.I. & Olukanmi, P.O. (2026). Automatic Diacritization "
            "Models for a High-Population Low-Resource African Language "
            "(Yoruba). Applied Sciences, 16(12), 6195. "
            "https://doi.org/10.3390/app16126195 -- Table 4, mT5_base_yoruba_adr row, "
            "'the complete diacritic removal condition of the YAD test set' "
            "(yad_test.json specifically, not yad2_test.json which has "
            "word-deletion/reordering perturbations)."
        ),
        "published_results": PUBLISHED_RESULTS,
        "tolerance": TOLERANCE,
        "comparison": comparison,
        "n_metrics_within_tolerance": n_within_tolerance,
        "n_metrics_total": len(comparison),
        "caveats": [
            (
                "DER/WDER formula not confirmed to match Ayoola & Olukanmi's own "
                "definition -- DER is not standardized across this literature "
                "(see module docstring); CER/WER/BLEU/ChrF are lower-risk."
            ),
            (
                "BLEU/ChrF tokenizer not confirmed to match -- AfriNorm uses "
                "sacrebleu's default tokenizer; a related paper in this same "
                "benchmark lineage (the original YAD paper) used the 'intl' "
                "tokenizer for BLEU specifically."
            ),
            (
                "max_length=128 is a reasonable-default assumption for mT5 "
                "subword-token generation length, not confirmed against the "
                "paper's own (undocumented) generation settings."
            ),
        ],
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    results_path = work_dir / "reproduce_ayoola_yad_results.json"
    results_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
