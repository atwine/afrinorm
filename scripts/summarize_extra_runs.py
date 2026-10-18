"""Summarize the extra GPU runs of 2026-10-18 against the existing results.

* Joint model (run plan #25, results/gpu/0010..0012) against the per-language
  ByT5-small models (results/train_5seed.json), matched by seed (42, 43, 44):
  per-language means, the 15 paired differences, and an exact paired sign-flip
  test on them.
* ByT5-base on Yoruba (results/gpu/0008-base-yor) against ByT5-small's five seeds.
* Ewe at 10 epochs, seeds 42 (results/train_ext_t14.json), 43 and 44
  (results/gpu/0006, 0007). train_ext_t14.json records no seed: it ran before
  --seed existed, with TrainConfig's default seed of 42.

All scores are the projected (paper) scores. Writes results/extra_runs_summary.json.
Run from the repo root:
    python scripts/summarize_extra_runs.py
"""

from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GPU = ROOT / "results" / "gpu"
OUTPUT = ROOT / "results" / "extra_runs_summary.json"
LANGS = ("ibo", "wol", "yor", "fon", "bbj")
JOINT_JOBS = {42: "0010-joint-seed42", 43: "0011-joint-seed43", 44: "0012-joint-seed44"}
METRICS = ("der", "cer", "diacritic_f1")


def load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("errors"):
        raise SystemExit(f"{path} records errors; not summarizing it")
    return data


def mean_std(values: list[float]) -> dict:
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "n": len(values)}


def exact_sign_flip_p(differences: list[float]) -> float:
    """Two-sided exact paired test: the share of all 2^n sign assignments whose mean
    difference is at least as far from zero as the observed one."""
    observed = abs(statistics.mean(differences))
    flips = list(itertools.product((1, -1), repeat=len(differences)))
    hits = sum(abs(statistics.mean(s * d for s, d in zip(signs, differences, strict=True)))
               >= observed - 1e-12 for signs in flips)
    return hits / len(flips)


def joint_vs_separate(separate: dict) -> dict:
    joint = {seed: load(GPU / job / "result.json")["summary"] for seed, job in JOINT_JOBS.items()}
    out = {"seeds": sorted(JOINT_JOBS), "by_language": {}, "pairs": [], "ranking_by_seed": {}}
    for lang in LANGS:
        entry = {}
        for metric in METRICS:
            j = [joint[s][lang]["seeds"][str(s)]["scores"][metric] for s in JOINT_JOBS]
            m = [separate[lang]["per_seed"][str(s)][metric] for s in JOINT_JOBS]
            entry[metric] = {"joint": mean_std(j), "separate_same_seeds": mean_std(m),
                             "separate_all_5_seeds": separate[lang]["projected"][metric]}
        out["by_language"][lang] = entry
        for s in JOINT_JOBS:
            jd = joint[s][lang]["seeds"][str(s)]["scores"]["der"]
            sd = separate[lang]["per_seed"][str(s)]["der"]
            out["pairs"].append({"lang": lang, "seed": s, "joint_der": jd, "separate_der": sd,
                                 "difference": jd - sd, "relative": (jd - sd) / sd})
    for s in JOINT_JOBS:
        out["ranking_by_seed"][s] = sorted(
            LANGS, key=lambda lang: joint[s][lang]["seeds"][str(s)]["scores"]["der"])
    diffs = [p["difference"] for p in out["pairs"]]
    rel = [p["relative"] for p in out["pairs"]]
    out["der_paired"] = {"n_pairs": len(diffs), "joint_lower": sum(d < 0 for d in diffs),
                         "joint_higher": sum(d > 0 for d in diffs),
                         "mean_difference": statistics.mean(diffs),
                         "mean_relative_difference": statistics.mean(rel),
                         "exact_sign_flip_p_two_sided": exact_sign_flip_p(diffs),
                         "note": ("The 15 pairs are not independent: within one seed the five "
                                  "languages share one joint model. by_seed treats the seed as "
                                  "the unit (n=3); there the smallest attainable two-sided p is 0.25.")}
    out["der_paired"]["by_seed"] = {
        s: {"mean_relative_difference": statistics.mean(p["relative"] for p in out["pairs"]
                                                        if p["seed"] == s),
            "languages_where_joint_lower": sum(p["difference"] < 0 for p in out["pairs"]
                                               if p["seed"] == s)}
        for s in JOINT_JOBS}
    per_seed_means = [statistics.mean(p["difference"] for p in out["pairs"] if p["seed"] == s)
                      for s in JOINT_JOBS]
    out["der_paired"]["by_seed_exact_sign_flip_p_two_sided"] = exact_sign_flip_p(per_seed_means)
    return out


def base_vs_small(separate: dict) -> dict:
    base = load(GPU / "0008-base-yor" / "result.json")["summary"]["yor"]
    out = {"model": base.get("model_name"), "seeds": sorted(int(s) for s in base["seeds"])}
    for metric in METRICS:
        out[metric] = {"byt5_base": mean_std([v["scores"][metric] for v in base["seeds"].values()]),
                       "byt5_small_5_seeds": separate["yor"]["projected"][metric]}
    return out


def ewe_three_seeds() -> dict:
    runs = {42: load(ROOT / "results" / "train_ext_t14.json")["summary"]["ewe"],
            43: load(GPU / "0006-ewe-seed43" / "result.json")["summary"]["ewe"],
            44: load(GPU / "0007-ewe-seed44" / "result.json")["summary"]["ewe"]}
    for seed, run in runs.items():
        if run["epochs"] != 10 or run["metric_for_best_model"] != "cer":
            raise SystemExit(f"Ewe seed {seed} is not the 10-epoch CER-selected run")
    return {"seeds": sorted(runs), "per_seed": {s: {m: r["after"][m] for m in METRICS}
                                                 for s, r in runs.items()},
            **{m: mean_std([r["after"][m] for r in runs.values()]) for m in METRICS}}


def main() -> None:
    separate = load(ROOT / "results" / "train_5seed.json")["summary"]
    result = {"_about": ("Extra GPU runs of 2026-10-18 against existing results; projected scores. "
                         "Produced by scripts/summarize_extra_runs.py."),
              "joint_vs_separate": joint_vs_separate(separate),
              "byt5_base_vs_small_yor": base_vs_small(separate),
              "ewe_10_epochs_three_seeds": ewe_three_seeds()}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    j = result["joint_vs_separate"]
    for lang in LANGS:
        d = j["by_language"][lang]["der"]
        print(f"  {lang}: joint DER {d['joint']['mean']:.4f} ± {d['joint']['std']:.4f} vs separate "
              f"{d['separate_same_seeds']['mean']:.4f} ± {d['separate_same_seeds']['std']:.4f} "
              f"(5 seeds {d['separate_all_5_seeds']['mean']:.4f})")
    print(f"  pairs: {j['der_paired']}")
    print(f"  joint ranking by seed: {j['ranking_by_seed']}")
    b = result["byt5_base_vs_small_yor"]["der"]
    print(f"  yor ByT5-base DER {b['byt5_base']['mean']:.4f} ± {b['byt5_base']['std']:.4f} vs small "
          f"{b['byt5_small_5_seeds']['mean']:.4f} ± {b['byt5_small_5_seeds']['std']:.4f}")
    e = result["ewe_10_epochs_three_seeds"]
    print(f"  ewe DER {e['der']['mean']:.4f} ± {e['der']['std']:.4f} (seeds {e['per_seed']})")


if __name__ == "__main__":
    main()
