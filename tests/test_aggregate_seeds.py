"""Tests for scripts/aggregate_seeds.py: pooling seed results and the exact
permutation p-value used in Section 6."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aggregate_seeds", ROOT / "scripts" / "aggregate_seeds.py")
agg = importlib.util.module_from_spec(spec)
sys.modules["aggregate_seeds"] = agg
spec.loader.exec_module(agg)


def _summary(seeds: dict, n_test: int = 10, unprojected: bool = False) -> dict:
    out = {}
    for lang in agg.LANGS:
        out[lang] = {"n_test": n_test, "epochs": 5, "metric_for_best_model": "cer", "seeds": {}}
        for seed, der in seeds.items():
            entry = {"scores": {"der": der, "cer": der / 10}, "elapsed_minutes": 1.0}
            if unprojected:
                entry["scores_unprojected"] = {"der": der, "cer": der / 5}
            out[lang]["seeds"][str(seed)] = entry
    return {"summary": out, "errors": {}}


def test_merge_pools_all_five_seeds_in_order():
    merged = agg.merge_seeds(_summary({42: 0.1, 43: 0.2, 44: 0.3}),
                             _summary({46: 0.5, 45: 0.4}, unprojected=True))
    assert list(merged["ibo"]["seeds"]) == [42, 43, 44, 45, 46]
    assert list(merged["ibo"]["seeds_unprojected"]) == [45, 46]


def test_merge_refuses_a_config_mismatch():
    with pytest.raises(ValueError, match="n_test differs"):
        agg.merge_seeds(_summary({42: 0.1}), _summary({45: 0.4}, n_test=11, unprojected=True))


def test_merge_refuses_a_seed_in_both_sources():
    with pytest.raises(ValueError, match="appear in both"):
        agg.merge_seeds(_summary({42: 0.1, 45: 0.2}), _summary({45: 0.4}, unprojected=True))


def test_mean_std_uses_the_sample_std():
    stats = agg.mean_std({42: {"der": 1.0}, 43: {"der": 2.0}, 44: {"der": 3.0}})["der"]
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["std"] == pytest.approx(1.0)
    assert (stats["min"], stats["max"], stats["n"]) == (1.0, 3.0, 3)


def test_exact_permutation_p_matches_the_known_spearman_table():
    # n = 5, rho = 1 - sum(d^2) / 20. |rho| >= 0.8 means sum(d^2) <= 4: the identity, the
    # 4 adjacent swaps and the 3 pairs of disjoint adjacent swaps, so 8 orderings in each
    # direction and p = 16/120 (the 0.13 in Section 6). One swap gives rho = 0.9, p = 10/120.
    assert agg.exact_permutation_p([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(16 / 120)
    assert agg.exact_permutation_p([1, 2, 3, 4, 5], [2, 1, 3, 4, 5]) == pytest.approx(10 / 120)
    assert agg.exact_permutation_p([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(2 / 120)
