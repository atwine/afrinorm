"""Pool ByT5 seeds 42-44 (results/train_3seed.json) with seeds 45-46 (the GPU
mailbox run, results/gpu/0004-seeds-45-46/result.json) into one five-seed
result, and redo the Section 6 complexity correlations against it.

Why the two sources can be pooled: both score the test set after skeleton
projection with the same training script defaults. Seeds 45-46 went through
`_server_run_harness.predict_with_and_without_projection`, which decodes with
`enforce_skeleton=False` and then applies `project_to_skeleton` per sentence,
which is exactly what `generate_predictions(enforce_skeleton=True)` does for
seeds 42-44 (src/afrinorm/models/byt5.py). The script still checks that the
config each run recorded (n_test, epochs, selection metric) is identical.

Writes results/train_5seed.json. Run from the repo root:
    python scripts/aggregate_seeds.py
"""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

THREE_SEED = ROOT / "results" / "train_3seed.json"
EXTRA_SEEDS = ROOT / "results" / "gpu" / "0004-seeds-45-46" / "result.json"
OUTPUT = ROOT / "results" / "train_5seed.json"
LANGS = ("bbj", "fon", "ibo", "wol", "yor")
SHARED_CONFIG = ("n_test", "epochs", "metric_for_best_model")
COMPLEXITY = (("rune_surprisal", "RS"), ("diacritic_token_surprisal", "DTS"),
              ("diacritic_structural_surprisal", "DSS"), ("diacritic_density", "density"))


def merge_seeds(three: dict, extra: dict) -> dict:
    """{lang: {"config": ..., "seeds": {seed: scores}, "seeds_unprojected": {...}}}."""
    merged = {}
    for lang in LANGS:
        old, new = three["summary"][lang], extra["summary"][lang]
        for key in SHARED_CONFIG:
            if old[key] != new[key]:
                raise ValueError(f"{lang}: {key} differs ({old[key]!r} vs {new[key]!r})")
        seeds = {int(s): v["scores"] for s, v in old["seeds"].items()}
        overlap = seeds.keys() & {int(s) for s in new["seeds"]}
        if overlap:
            raise ValueError(f"{lang}: seeds {sorted(overlap)} appear in both sources")
        seeds |= {int(s): v["scores"] for s, v in new["seeds"].items()}
        merged[lang] = {
            "config": {key: old[key] for key in SHARED_CONFIG},
            "seeds": dict(sorted(seeds.items())),
            "seeds_unprojected": {int(s): v["scores_unprojected"]
                                  for s, v in sorted(new["seeds"].items())},
            "elapsed_minutes": {int(s): v["elapsed_minutes"]
                                for src in (old, new) for s, v in src["seeds"].items()},
        }
    return merged


def mean_std(per_seed: dict) -> dict:
    """{metric: {"mean", "std" (sample, n-1), "min", "max", "n"}} across seeds."""
    metrics = next(iter(per_seed.values())).keys()
    out = {}
    for metric in metrics:
        values = [scores[metric] for scores in per_seed.values()]
        out[metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values),
                       "min": min(values), "max": max(values), "n": len(values)}
    return out


def rankings_by_seed(merged: dict, metric: str = "der") -> dict:
    """For each seed, the languages ordered best (lowest) to worst."""
    seeds = next(iter(merged.values()))["seeds"].keys()
    return {seed: sorted(LANGS, key=lambda lang: merged[lang]["seeds"][seed][metric])
            for seed in seeds}


def spearman(xs: list[float], ys: list[float]) -> float:
    from afrinorm.eval.complexity import spearman_correlation
    return spearman_correlation(xs, ys)


def exact_permutation_p(xs: list[float], ys: list[float]) -> float:
    """Two-sided exact p for Spearman's rho: the share of all orderings of ys whose
    |rho| is at least the observed |rho| (120 orderings for five languages)."""
    observed = abs(spearman(xs, ys))
    perms = list(itertools.permutations(ys))
    hits = sum(abs(spearman(xs, list(p))) >= observed - 1e-12 for p in perms)
    return hits / len(perms)


def complexity_correlations(der_by_lang: dict) -> dict:
    from afrinorm.data.afriadr import load_split
    from afrinorm.eval.complexity import compute_complexity_profile

    profiles = {}
    for lang in LANGS:
        texts = [ex.target for split in ("train", "validation", "test")
                 for ex in load_split(lang, split)]
        profiles[lang] = compute_complexity_profile(lang, texts)
    der = [der_by_lang[lang] for lang in LANGS]
    out = {}
    for attr, label in COMPLEXITY:
        values = [getattr(profiles[lang], attr) for lang in LANGS]
        out[label] = {"values": dict(zip(LANGS, values, strict=True)),
                      "spearman_vs_der": spearman(values, der),
                      "exact_two_sided_p": exact_permutation_p(values, der)}
    return out


def main() -> None:
    three = json.loads(THREE_SEED.read_text(encoding="utf-8"))
    extra = json.loads(EXTRA_SEEDS.read_text(encoding="utf-8"))
    if three.get("errors") or extra.get("errors"):
        raise SystemExit("a source result file records errors; not pooling it")
    merged = merge_seeds(three, extra)
    summary = {}
    for lang, data in merged.items():
        summary[lang] = {**data["config"],
                         "seeds": sorted(data["seeds"]),
                         "projected": mean_std(data["seeds"]),
                         "projected_seeds_42_44": mean_std(
                             {s: v for s, v in data["seeds"].items() if s <= 44}),
                         "per_seed": data["seeds"],
                         "unprojected_seeds_45_46": data["seeds_unprojected"],
                         "elapsed_minutes": data["elapsed_minutes"]}
    der_mean = {lang: summary[lang]["projected"]["der"]["mean"] for lang in LANGS}
    result = {
        "_about": ("Five ByT5-small seeds (42-46) per language, scored after skeleton projection. "
                   "Seeds 42-44 from results/train_3seed.json, seeds 45-46 from "
                   "results/gpu/0004-seeds-45-46/result.json. std is the sample std (n-1). "
                   "Produced by scripts/aggregate_seeds.py."),
        "sources": {"seeds_42_44": str(THREE_SEED.relative_to(ROOT).as_posix()),
                    "seeds_45_46": str(EXTRA_SEEDS.relative_to(ROOT).as_posix())},
        "summary": summary,
        "der_ranking_by_seed": rankings_by_seed(merged),
        "der_ranking_by_mean": sorted(LANGS, key=der_mean.get),
        "complexity_vs_der_mean": complexity_correlations(der_mean),
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    for lang in result["der_ranking_by_mean"]:
        p = summary[lang]["projected"]
        print(f"  {lang}: DER {p['der']['mean']:.4f} ± {p['der']['std']:.4f} "
              f"(range {p['der']['min']:.4f}-{p['der']['max']:.4f}), "
              f"CER {p['cer']['mean']:.4f} ± {p['cer']['std']:.4f}")
    for seed, order in result["der_ranking_by_seed"].items():
        print(f"  seed {seed}: {' < '.join(order)}")
    for label, c in result["complexity_vs_der_mean"].items():
        print(f"  {label}: rho {c['spearman_vs_der']:+.2f}, exact p {c['exact_two_sided_p']:.3f}")


if __name__ == "__main__":
    main()
