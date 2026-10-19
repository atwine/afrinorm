"""Write paper_figures/README.md: an index of the paper's figures and where each one sits.

For every figure in PAPER_DRAFT.md it lists the section and line, the first sentence of the
caption, the files, the function that draws it, the result files it reads, its size, and its
smallest text at the journal's final width. It also records the journal's artwork rules, so a
reviewer comment about a figure can be traced to the code and data in one step.

Usage: python scripts/index_paper_figures.py
Run it after scripts/make_paper_figures.py or after editing a caption. tests/test_paper_figures_index.py
fails when the committed index is out of date.
"""

from __future__ import annotations

import ast
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "paper_figures"
PAPER = ROOT / "PAPER_DRAFT.md"
FIG_SCRIPT = ROOT / "scripts" / "make_paper_figures.py"
GUIDELINES = "https://link.springer.com/journal/10579/submission-guidelines"
CHECKED = "2026-10-19"
# Inputs that do not come through load() from results/.
OTHER_INPUTS = {"fig2_config": ["configs/languages/bbj.yaml"]}
# Final sizes in mm: (width, maximum height) for Springer's large and small journal formats.
FORMATS = {"large format, 174 mm": (174.0, 234.0), "small format, 119 mm": (119.0, 195.0)}

HEADER = f"""# Paper figures

The final figures for `PAPER_DRAFT.md`, one PDF and one PNG per figure, named by figure number.

- **PDF**: vector, fonts embedded. This is the master copy for the journal. It converts to EPS,
  or to a TIFF at any resolution, without losing quality.
- **PNG**: 300 dpi, used by the HTML reading copy (`scripts/render_paper_html.py`).

Do not edit these files by hand. Each figure is drawn from `results/` by
`scripts/make_paper_figures.py`. To change one, edit its function, then run:

```
python scripts/make_paper_figures.py
python scripts/index_paper_figures.py
```

This file is written by `scripts/index_paper_figures.py`; edit that script, not this file.

## What the journal asks for

Language Resources and Evaluation (Springer), "Artwork and Illustrations Guidelines", read on
{CHECKED} at <{GUIDELINES}>:

- Vector figures preferably as EPS, with fonts embedded. Halftones as TIFF.
- Bitmap files: line art at least 1200 dpi, halftones 300 dpi, combination art (colour
  diagrams, figures with lettering) 600 dpi. The PNGs here are 300 dpi, so they are for
  reading, not for upload. Upload EPS or PDF made from the vector files.
- File names: "Fig" and the number, for example `Fig1.eps`.
- Width 174 mm and height up to 234 mm (large-format journals), or width 119 mm and height up
  to 195 mm (small-format journals). Which format LRE uses is still to confirm.
- Lettering about 8 to 12 pt at final size. No titles or captions inside the figure file.
- Captions go in the manuscript text and start with a bold "Fig." and the number, with no full
  stop at the end.
- Colour is free online. Figures should stay readable in black and white, and should use
  patterns as well as colour where colour carries meaning.
- Figures go inside the manuscript. Upload them separately only if the file is too large.
"""


def figure_places() -> dict[int, dict]:
    """Section, line and first caption sentence of every figure in the paper."""
    lines = PAPER.read_text(encoding="utf-8").splitlines()
    heading, out = "", {}
    for i, line in enumerate(lines):
        if line.startswith("#"):
            heading = re.sub(r"^(\d+)\.\s", r"\1 ", line.lstrip("#").strip())
        m = re.match(r"!\[Figure (\d+)\]\(paper_figures/([^)]+)\.png\)", line)
        if m:
            caption = re.sub(r"^Figure \d+:\s*", "", lines[i + 1].strip("* "))
            out[int(m.group(1))] = {"stem": m.group(2), "section": heading, "line": i + 1,
                                    "shows": caption.split(". ")[0].rstrip(".") + "."}
    return out


def _loads(node: ast.AST) -> list[str]:
    """The result files a call to load() reads, with f-string parts kept as {placeholders}."""
    files = []
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "load":
            arg = call.args[0]
            if isinstance(arg, ast.Constant):
                files.append(f"results/{arg.value}")
            elif isinstance(arg, ast.JoinedStr):
                parts = [v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}"
                         for v in arg.values]
                files.append("results/" + "".join(parts))
    return files


def drawing_code() -> dict[str, dict]:
    """For each figure file stem: the function that draws it and the result files it reads."""
    tree = ast.parse(FIG_SCRIPT.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    stems = {}
    for name, fn in funcs.items():
        for call in ast.walk(fn):
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "save":
                stems[call.args[1].value] = name
    names: dict[str, list[str]] = {}
    inputs: dict[str, list[str]] = {}
    for stmt in funcs["main"].body:
        if isinstance(stmt, ast.Assign):
            target, value = stmt.targets[0], stmt.value
            pairs = zip(target.elts, value.elts, strict=True) if isinstance(target, ast.Tuple) else [(target, value)]
            for t, v in pairs:
                names[t.id] = _loads(v)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fname = getattr(stmt.value.func, "id", "")
            if fname in funcs:
                files = []
                for arg in stmt.value.args:
                    files += names.get(arg.id, []) if isinstance(arg, ast.Name) else _loads(arg)
                inputs[fname] = files or OTHER_INPUTS.get(fname, [])
    return {stem: {"function": fn, "inputs": inputs.get(fn, [])} for stem, fn in stems.items()}


def pdf_facts(path: Path) -> tuple[float, float, float]:
    """Width and height in mm, and the smallest font size in pt, of a matplotlib PDF."""
    raw = path.read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", raw)
    sizes = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        try:
            sizes += [float(s) for s in re.findall(rb"(\d+(?:\.\d+)?) Tf", zlib.decompress(m.group(1)))]
        except zlib.error:
            continue
    return float(box.group(1)) / 72 * 25.4, float(box.group(2)) / 72 * 25.4, min(sizes, default=0.0)


def png_facts(path: Path) -> tuple[int, int, int]:
    """Pixel width, height and dpi from the PNG header and its pHYs chunk."""
    raw = path.read_bytes()
    width, height = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    phys = raw.find(b"pHYs")
    dpi = round(int.from_bytes(raw[phys + 4:phys + 8], "big") * 0.0254) if phys > 0 else 0
    return width, height, dpi


def build() -> str:
    places, code = figure_places(), drawing_code()
    rows = ["| Figure | Journal file | Section | What it shows |", "|---|---|---|---|"]
    blocks = []
    for n in sorted(places):
        p = places[n]
        c = code[p["stem"]]
        w, h, small = pdf_facts(FIGURES / f"{p['stem']}.pdf")
        pw, ph, dpi = png_facts(FIGURES / f"{p['stem']}.png")
        rows.append(f"| {n} | Fig{n} | {p['section']} | {p['shows']} |")
        fits = []
        for name, (fw, fh) in FORMATS.items():
            scale = min(1.0, fw / w, fh / h)
            fits.append(f"{name}: {'fits' if scale == 1 else f'scaled to {scale:.0%}'}, "
                        f"smallest text {small * scale:.1f} pt")
        blocks.append("\n".join([
            f"### Figure {n} (journal file `Fig{n}`)",
            "",
            f"- Where: {p['section']}, `PAPER_DRAFT.md` line {p['line']}",
            f"- Shows: {p['shows']}",
            (f"- Files: `{p['stem']}.pdf` (vector, {w:.0f} x {h:.0f} mm), "
             f"`{p['stem']}.png` ({pw} x {ph} px, {dpi} dpi)"),
            f"- Drawn by: `{c['function']}()` in `scripts/make_paper_figures.py`",
            "- Reads: " + (", ".join(f"`{f}`" for f in c["inputs"]) or "nothing (a diagram)"),
            f"- Smallest text now: {small:.1f} pt. At final size: " + "; ".join(fits) + ".",
        ]))
    return "\n".join([HEADER, "## Index", "", *rows, "", *[b + "\n" for b in blocks]]).rstrip() + "\n"


def main() -> None:
    (FIGURES / "README.md").write_text(build(), encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / 'README.md'}")


if __name__ == "__main__":
    main()
