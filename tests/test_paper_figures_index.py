"""Drift test for scripts/index_paper_figures.py.

paper_figures/README.md must equal what the script writes now. It fails when a figure, a caption
or a figure's section changed without the index being regenerated, or when the index was edited
by hand."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("index_paper_figures", ROOT / "scripts" / "index_paper_figures.py")
idx = importlib.util.module_from_spec(spec)
sys.modules["index_paper_figures"] = idx
spec.loader.exec_module(idx)


def test_committed_index_matches_the_paper_and_the_figures():
    committed = (ROOT / "paper_figures" / "README.md").read_text(encoding="utf-8")
    assert committed == idx.build(), "regenerate with scripts/index_paper_figures.py"


def test_every_figure_in_the_paper_has_its_files():
    places = idx.figure_places()
    assert places, "no figures found in PAPER_DRAFT.md; did the caption format change?"
    assert sorted(places) == list(range(1, len(places) + 1)), "figure numbers are not consecutive"
    for n, place in places.items():
        for ext in ("pdf", "png"):
            assert (ROOT / "paper_figures" / f"{place['stem']}.{ext}").exists(), f"Figure {n}: no .{ext}"
