"""Local (non-Kaggle) driver for T8c's calibration check -- inference-only,
no training, so this doesn't need Kaggle GPU. Mirrors
scripts/kaggle/reproduce_ayoola_yad/reproduce_ayoola_yad.py's main() but
without the Kaggle-specific package-install/path steps.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "scripts" / "kaggle" / "reproduce_ayoola_yad"))

from reproduce_ayoola_yad import DIACRITIC_CONDITION, MAX_LENGTH, MODEL_NAME, compare_to_published

from afrinorm.data.yad import load_split
from afrinorm.eval.metrics import compute_truncation_rate, evaluate_all
from afrinorm.models.byt5 import generate_predictions, load_model_and_tokenizer

print("Loading pre-existing checkpoint", MODEL_NAME, "...", flush=True)
model, tokenizer = load_model_and_tokenizer(MODEL_NAME, use_fast=False)

print("Loading YAD test split, condition=", DIACRITIC_CONDITION, "...", flush=True)
test_examples = load_split("test", diacritic_condition=DIACRITIC_CONDITION)
print("n_test =", len(test_examples), flush=True)
refs = [ex.target for ex in test_examples]
texts = [ex.text for ex in test_examples]

print("Generating predictions (max_length=", MAX_LENGTH, ") ...", flush=True)
hyps = generate_predictions(
    model, tokenizer, texts,
    max_length=MAX_LENGTH, no_repeat_ngram_size=0, enforce_skeleton=False,
)

print("Scoring ...", flush=True)
afrinorm_scores = evaluate_all(refs, hyps)
fraction_truncated = compute_truncation_rate(refs, hyps)
comparison = compare_to_published(afrinorm_scores)
n_within = sum(1 for c in comparison.values() if c["within_tolerance"])

result = {
    "model_name": MODEL_NAME,
    "n_test": len(test_examples),
    "afrinorm_scores": afrinorm_scores,
    "fraction_truncated_under_60pct": fraction_truncated,
    "comparison": comparison,
    "n_metrics_within_tolerance": n_within,
    "n_metrics_total": len(comparison),
}
Path("local_reproduce_ayoola_yad_results.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("WROTE local_reproduce_ayoola_yad_results.json", flush=True)
print(f"{n_within}/{len(comparison)} metrics within tolerance", flush=True)
