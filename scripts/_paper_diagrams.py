"""Diagram figures for the paper (Figure 1 and Figure 2), drawn with matplotlib.

Imported by scripts/make_paper_figures.py. Diagrams use a fixed coordinate grid in which one unit
is 0.1 inch, so sizes read directly as page measurements. The close-ups of steps 3 and 4 use a real
Yoruba test sentence and the model's saved output for it; file and function names are the real
ones in this repository.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# Palette (dataviz reference slots) and tints
LANG, LANG_T, LANG_D = "#eb6834", "#fdeee6", "#b9471b"
SHARED, SHARED_T, SHARED_D = "#2a78d6", "#e9f1fb", "#1d5aa6"
OUTC, OUT_T, OUT_D = "#1baf7a", "#e5f6ef", "#13805a"
MAF, MAF_T = "#eda100", "#fdf4dc"
INK, INK2, MUTED, RULE = "#1d1d1b", "#4f4e4a", "#8a8984", "#d9d7d1"
WHITE = "#ffffff"

MONO = "DejaVu Sans Mono"

YOR_IN = "Sugbon sibesibe, Mama o gbagbo"
YOR = unicodedata.normalize("NFC", "Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́")
# The step 4 close-up draws the projection of one real test sentence, as the per-language Yoruba
# model (seed 45) restored it: line 65, a sentence whose first word carries five marks.
EXAMPLE_FILE = (Path(__file__).resolve().parent.parent / "results" / "gpu" / "0004-seeds-45-46"
                / "predictions" / "yor_seed45.jsonl")
EXAMPLE_LINE = 65
EXAMPLE_NOTE = "a Yorùbá test sentence and the trained model's output"
AFRIADR = ["bbj", "fon", "ibo", "wol", "yor"]
MAFAND = ["ewe", "bam", "twi"]
NAMES = {"bbj": "Ghomálá'", "fon": "Fon", "ibo": "Igbo", "wol": "Wolof", "yor": "Yorùbá",
         "ewe": "Ewe", "bam": "Bambara", "twi": "Twi"}


# ---------- primitives -------------------------------------------------------------------------

def canvas(w: float, h: float):
    fig = plt.figure(figsize=(w / 10, h / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec="none", lw=0.8, r=1.0, z=1, ls="-", alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls, alpha=alpha))


def text(ax, x, y, s, size=7.5, color=INK, weight="normal", ha="left", va="center", family=None,
         z=6, style="normal", rotation=0, ls=1.25):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            family=family or "DejaVu Sans", zorder=z, fontstyle=style, rotation=rotation,
            linespacing=ls)


def arrow(ax, p0, p1, color=INK2, lw=1.0, ms=8, rad=0.0, z=3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0,
                                 shrinkB=0, linestyle=ls))


def chip_w(s, size):
    return len(s) * 0.62 * size / 7.2 + 1.4


def chip(ax, x, y, s, fc, tc=INK, size=6.8, h=2.5, ec="none", family=None, weight="normal",
         z=6):
    w = chip_w(s, size)
    box(ax, x, y - h / 2, w, h, fc=fc, ec=ec, lw=0.6, r=h / 2.4, z=z)
    text(ax, x + w / 2, y, s, size=size, color=tc, ha="center", family=family, weight=weight,
         z=z + 1)
    return w


def badge(ax, x, y, n, color, r=1.7, size=8):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=7))
    text(ax, x, y, str(n), size=size, color=WHITE, weight="bold", ha="center", z=8)


# ---------- reusable inset drawings ------------------------------------------------------------

def yaml_card(ax, x, y, w, h, title=True):
    """Mini configuration file, top-left anchored at (x, y + h)."""
    box(ax, x, y, w, h, fc=WHITE, ec=LANG, lw=0.8, r=0.8, z=4)
    if title:
        box(ax, x, y + h - 2.4, w, 2.4, fc=LANG_T, ec="none", r=0.8, z=4)
        text(ax, x + 1, y + h - 1.2, "configs/languages/bbj.yaml", size=5.8, color=LANG_D,
             family=MONO, z=6)
    lines = [("language:", " ghomala"), ("iso_code:", " bbj"),
             ("diacritic_inventory:", " [...]  # 10 marks"), ("source_corpus:", " afriadr")]
    top = y + h - (3.6 if title else 1.6)
    for i, (k, v) in enumerate(lines):
        yy = top - i * 1.9
        text(ax, x + 1, yy, k, size=5.9, color=LANG_D, family=MONO)
        text(ax, x + 1 + len(k) * 0.5, yy, v, size=5.9, color=INK, family=MONO)


def loader_card(ax, x, y, w, h):
    box(ax, x, y, w, h, fc=WHITE, ec=LANG, lw=0.8, r=0.8, z=4)
    text(ax, x + 1, y + h - 1.6, "load_split(lang, split)", size=6.2, color=LANG_D, family=MONO)
    text(ax, x + 1, y + h - 3.6, "returns (input, target) pairs", size=5.9, color=INK2)


def pair_rows(ax, x, y, w):
    """Input and target sentences, stacked. (x, y) = top-left."""
    chip(ax, x, y, "input", "#f1f0ec", INK2, size=6)
    text(ax, x + 6.2, y, YOR_IN, size=7, color=INK2)
    chip(ax, x, y - 3.2, "target", LANG_T, LANG_D, size=6)
    text(ax, x + 6.2, y - 3.2, YOR, size=7, color=INK)


def nfc_example(ax, x, y):
    """(x, y) = left centre."""
    text(ax, x, y + 1.2, "o + dot below + acute", size=7.2, color=INK2)
    text(ax, x, y - 1.6, "separate marks, in any order", size=5.6, color=MUTED)
    arrow(ax, (x + 14.6, y + 1.2), (x + 17.6, y + 1.2), color=SHARED, lw=1.0, ms=7)
    text(ax, x + 18.8, y + 1.2, "ọ́", size=11, color=SHARED_D)
    text(ax, x + 18.8, y - 1.6, "NFC: one fixed form", size=5.6, color=MUTED)


def bytes_example(ax, x, y, sentence, joint=True):
    """The start of `sentence` as the bytes the model reads. (x, y) = top-left."""
    head = sentence[:9].rstrip()
    text(ax, x, y, " ".join(f"{b:02X}" for b in head.encode("utf-8")) + " …", size=6.6,
         color=SHARED_D, family=MONO)
    text(ax, x, y - 1.9, f"“{head}…” as UTF-8 bytes: no vocabulary needed", size=5.6,
         color=MUTED)
    if joint:
        w = chip(ax, x, y - 4.6, "<yor>", SHARED_T, SHARED_D, size=6.2, family=MONO,
                 ec=SHARED)
        text(ax, x + w + 0.8, y - 4.6, " ".join(sentence.split()[:2]) + " …", size=6.6,
             color=INK2)
        text(ax, x, y - 6.5, "joint model: a language tag starts each input", size=5.6,
             color=MUTED)


def letters_with_marks(word):
    """Each letter of `word` together with its combining marks, in order."""
    out = []
    for c in unicodedata.normalize("NFD", word):
        if unicodedata.combining(c) and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def projection_grid(ax, x, y, w, word_in, word_out, label_w=11.0, size=8.5):
    """Skeleton projection, letter by letter: the input's letters, the marks the output puts on
    each, and the result. (x, y) = top-left. Returns height used."""
    out = letters_with_marks(word_out)
    letters = list(word_in)
    assert [c[0] for c in out] == letters, (word_in, word_out)
    names = [[mark_name(m) for m in c[1:]] for c in out]
    marks = [n[0].replace(" ", "\n") if len(n) == 1 else "\n+ ".join(n) for n in names]
    result = [unicodedata.normalize("NFC", c) for c in out]
    cw = (w - label_w) / len(letters)
    rows = [("input letters", letters, "#f1f0ec", INK2, "kept"),
            ("model's marks", marks, SHARED_T, SHARED_D, "taken"),
            ("output", result, OUT_T, OUT_D, "")]
    rh = 3.4
    for r, (lab, cells, fc, tc, _) in enumerate(rows):
        yy = y - r * (rh + 0.7)
        if label_w > 0:
            text(ax, x, yy - rh / 2, lab, size=5.8, color=INK2)
        for i, c in enumerate(cells):
            cx = x + label_w + i * cw
            box(ax, cx + 0.2, yy - rh, cw - 0.4, rh, fc=fc, ec="none", r=0.5, z=4)
            if c and r == 1:
                text(ax, cx + cw / 2, yy - rh / 2, c, size=min(4.8, size * 0.62), color=tc,
                     ha="center", ls=1.0)
            elif c:
                text(ax, cx + cw / 2, yy - rh / 2 - 0.1, c, size=size, color=tc, ha="center")
    return 3 * rh + 2 * 0.7


def metric_chips(ax, x, y, w, size=6.2):
    """(x, y) = top-left. Returns rows used."""
    names = ["DER", "CER", "WER", "WDER", "BLEU", "ChrF", "Precision", "Recall", "F1"]
    cx, cy = x, y
    for n in names:
        cwid = chip_w(n, size)
        if cx + cwid > x + w:
            cx, cy = x, cy - 3.0
        chip(ax, cx, cy, n, OUT_T, OUT_D, size=size)
        cx += cwid + 0.6
    cwid = chip_w("SVR", size)
    if cx + cwid > x + w:
        cx, cy = x, cy - 3.0
    chip(ax, cx, cy, "SVR", WHITE, OUT_D, size=size, ec=OUTC, weight="bold")
    return cy


def model_choice(ax, x, y, w, h):
    """Per-language models versus one joint model. (x, y) = bottom-left."""
    half = (w - 2) / 2
    # per-language
    box(ax, x, y, half, h, fc=WHITE, ec=SHARED, lw=0.7, r=0.8, z=4)
    text(ax, x + half / 2, y + h - 1.6, "one model per language", size=6.2, color=SHARED_D,
         ha="center", weight="bold")
    bw = (half - 2) / 5
    for i, lang in enumerate(AFRIADR):
        bx = x + 1 + i * bw
        box(ax, bx + 0.2, y + 1.2, bw - 0.4, h - 4.6, fc=SHARED_T, ec="none", r=0.5, z=5)
        text(ax, bx + bw / 2, y + 1.2 + (h - 4.6) / 2, lang, size=5.6, color=SHARED_D,
             ha="center", family=MONO)
    # joint
    jx = x + half + 2
    box(ax, jx, y, half, h, fc=WHITE, ec=SHARED, lw=0.7, r=0.8, z=4)
    text(ax, jx + half / 2, y + h - 1.6, "one joint model", size=6.2, color=SHARED_D,
         ha="center", weight="bold")
    box(ax, jx + 1, y + 1.2, half - 2, h - 4.6, fc=SHARED_T, ec="none", r=0.5, z=5)
    tags = " ".join(f"<{lang}>" for lang in AFRIADR)
    text(ax, jx + half / 2, y + 1.2 + (h - 4.6) / 2, tags, size=4.9, color=SHARED_D,
         ha="center", family=MONO)


def lang_chips_column(ax, x, y, w):
    """Language chips grouped by corpus, white with coloured borders. (x, y) = top-left."""
    text(ax, x, y, "AfriADR", size=6.4, color=LANG_D, weight="bold")
    yy = y - 2.7
    for i, lang in enumerate(AFRIADR):
        cx = x + (i % 2) * (w / 2)
        chip(ax, cx, yy - (i // 2) * 3.0, f"{lang}  {NAMES[lang]}", WHITE, LANG_D, size=5.8,
             ec=LANG)
    yy = yy - 3 * 3.0 - 0.6
    text(ax, x, yy, "MAFAND-MT", size=6.4, color="#a87200", weight="bold")
    yy -= 2.7
    for i, lang in enumerate(MAFAND):
        cx = x + (i % 2) * (w / 2)
        chip(ax, cx, yy - (i // 2) * 3.0, f"{lang}  {NAMES[lang]}", WHITE, "#8a5d00", size=5.8,
             ec=MAF)
    return yy - 2 * 3.0


def real_example():
    """(input, output) of one saved test prediction, for the close-ups of steps 3 and 4."""
    row = json.loads(EXAMPLE_FILE.read_text(encoding="utf-8").splitlines()[EXAMPLE_LINE])
    return row["input"], unicodedata.normalize("NFC", row["hypothesis"])


def draw_workflow():
    """Figure 1: how AfriNorm works, as a numbered spine with a close-up beside each step."""
    sentence_in, sentence_out = real_example()
    W, H = 70, 92
    fig, ax = canvas(W, H)
    sx = 35.0
    nodes = [("Add a language", LANG, 87.0), ("Prepare text", SHARED, 67.5),
             ("Train", SHARED, 55.5), ("Restore", SHARED, 33.5), ("Score", OUTC, 14.5),
             ("Release", OUTC, 3.4)]
    ax.plot([sx, sx], [nodes[-1][2], nodes[0][2]], color=RULE, lw=3.0, zorder=1,
            solid_capstyle="round")
    for i, (name, c, y) in enumerate(nodes):
        ax.add_patch(Circle((sx, y), 2.6, fc=WHITE, ec=c, lw=1.6, zorder=4))
        text(ax, sx, y, str(i + 1), size=8.5, color=c, weight="bold", ha="center", z=5)
    y = nodes[0][2]
    text(ax, sx + 4.0, y + 0.6, "Add a language", size=8.6, color=LANG_D, weight="bold")
    text(ax, sx + 4.0, y - 1.8, "a configuration file, a data loader and a\nrun script; the shared code is unchanged",
         size=6.0, color=INK2, va="top")
    yaml_card(ax, 3.0, y - 9.5, 27.0, 11.0)
    loader_card(ax, 3.0, y - 16.0, 27.0, 5.2)
    ax.plot([30.0, sx - 2.6], [y - 3.0, y], color=LANG, lw=0.8, zorder=2)
    y = nodes[1][2]
    text(ax, sx - 4.0, y + 0.6, "Prepare text", size=8.6, color=SHARED_D, weight="bold",
         ha="right")
    text(ax, sx - 4.0, y - 1.8, "every accented letter stored\nin one Unicode form (NFC)",
         size=6.0, color=INK2, va="top", ha="right")
    box(ax, 38.0, y - 4.5, 31.0, 9.0, fc=WHITE, ec=SHARED, lw=0.7, r=0.8, z=3)
    nfc_example(ax, 39.5, y)
    ax.plot([sx + 2.6, 38.0], [y, y], color=SHARED, lw=0.8, zorder=2)
    y = nodes[2][2]
    text(ax, sx + 4.0, y + 0.6, "Train ByT5-small", size=8.6, color=SHARED_D, weight="bold")
    text(ax, sx + 4.0, y - 1.8, "bytes in, bytes out: no vocabulary\nto build for a new language."
         "\nByT5-base can replace it.", size=6.0, color=INK2, va="top")
    box(ax, 2.0, y - 13.5, 30.0, 18.5, fc=WHITE, ec=SHARED, lw=0.7, r=0.8, z=3)
    bytes_example(ax, 3.2, y + 3.4, sentence_in, joint=False)
    model_choice(ax, 3.0, y - 12.5, 28.0, 10.6)
    ax.plot([32.0, sx - 2.6], [y, y], color=SHARED, lw=0.8, zorder=2)
    y = nodes[3][2]
    text(ax, sx - 4.0, y + 0.6, "Restore", size=8.6, color=SHARED_D, weight="bold", ha="right")
    text(ax, sx - 4.0, y - 1.8, "greedy decoding, then skeleton\nprojection: the model can change"
         "\nmarks but never letters", size=6.0, color=INK2, va="top", ha="right")
    box(ax, 38.0, y - 12.0, 31.0, 17.5, fc=WHITE, ec=SHARED, lw=0.7, r=0.8, z=3)
    n = 1
    while n < len(sentence_in.split()) and len(" ".join(sentence_in.split()[:n + 1])) <= 18:
        n += 1
    text(ax, 39.2, y + 3.6, " ".join(sentence_in.split()[:n]).rstrip(",") + " → "
         + " ".join(sentence_out.split()[:n]).rstrip(","), size=7.0, color=INK)
    projection_grid(ax, 39.2, y + 1.4, 28.6, sentence_in.split()[0].rstrip(","),
                    sentence_out.split()[0].rstrip(","), label_w=10.5, size=8.0)
    text(ax, 39.2, y - 11.1, EXAMPLE_NOTE, size=5.4, color=MUTED)
    ax.plot([sx + 2.6, 38.0], [y, y], color=SHARED, lw=0.8, zorder=2)
    y = nodes[4][2]
    text(ax, sx + 4.0, y + 0.6, "Score", size=8.6, color=OUT_D, weight="bold")
    text(ax, sx + 4.0, y - 1.8, "the same code for every language;\nfive seeds per AfriADR "
         "language", size=6.0, color=INK2, va="top")
    box(ax, 2.0, y - 6.0, 30.0, 11.5, fc=WHITE, ec=OUTC, lw=0.7, r=0.8, z=3)
    metric_chips(ax, 3.2, y + 3.0, 27.5)
    text(ax, 3.2, y - 4.4, "SVR: sentences whose letters changed", size=5.6, color=MUTED)
    ax.plot([32.0, sx - 2.6], [y, y], color=OUTC, lw=0.8, zorder=2)
    y = nodes[5][2]
    text(ax, sx + 4.0, y, "Release: code, configurations, results and models (planned)",
         size=6.4, color=OUT_D, weight="bold")
    return fig


# ---------- Figure 2: one configuration file, explained -----------------------------------------

MARK_NAMES = {"GRAVE ACCENT": "grave", "ACUTE ACCENT": "acute", "CIRCUMFLEX ACCENT": "circumflex",
              "TILDE": "tilde", "MACRON": "macron", "BREVE": "breve", "DOT ABOVE": "dot above",
              "DIAERESIS": "diaeresis", "RING ABOVE": "ring above", "CARON": "caron",
              "DOT BELOW": "dot below", "CEDILLA": "cedilla", "OGONEK": "ogonek",
              "VERTICAL LINE BELOW": "vertical\nline below", "TILDE BELOW": "tilde\nbelow",
              "GRAVE-MACRON": "grave-\nmacron", "MACRON-GRAVE": "macron-\ngrave"}


def mark_name(mark: str) -> str:
    return MARK_NAMES[unicodedata.name(mark).replace("COMBINING ", "")]


def mark_tile(ax, x, y, mark, fc, ec, tc, w=5.6, h=6.4):
    """One combining mark shown on the carrier letter o. (x, y) = bottom-left."""
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.6, r=0.6, z=4)
    text(ax, x + w / 2, y + h - 2.2, unicodedata.normalize("NFC", "o" + mark), size=12, color=tc,
         ha="center", z=6)
    text(ax, x + w / 2, y + 1.5, mark_name(mark), size=4.4, color=INK2, ha="center", z=6, ls=1.0)


def draw_config(configs_dir, code="bbj"):
    """Figure 2: a real language configuration file with each field explained."""
    from afrinorm.data.config import load_all_language_configs

    c = {cfg.iso_code: cfg for cfg in load_all_language_configs(configs_dir).values()}[code]
    lines = [("language:", c.language), ("iso_code:", c.iso_code), ("script:", c.script),
             ("diacritic_inventory:", f"{len(c.diacritic_inventory)} marks"),
             ("source_corpus:", c.source_corpus),
             ("skeleton_preserving:", str(c.skeleton_preserving).lower()),
             ("eval_metrics:", "[" + ", ".join(c.eval_metrics[:3]) + ", …]")]
    W, H = 70, 48
    fig, ax = canvas(W, H)
    dx0, dx1, top = 1.5, 31.0, H - 1.5
    lh = 3.6
    doc_h = 4.6 + len(lines) * lh
    box(ax, dx0, top - doc_h, dx1 - dx0, doc_h, fc=WHITE, ec=LANG, lw=0.9, r=1.0, z=2)
    box(ax, dx0, top - 3.0, dx1 - dx0, 3.0, fc=LANG_T, r=1.0, z=3)
    text(ax, dx0 + 1.2, top - 1.5, f"configs/languages/{code}.yaml", size=6.4, color=LANG_D,
         family=MONO)
    ys = []
    for i, (k, v) in enumerate(lines):
        y = top - 5.2 - i * lh
        text(ax, dx0 + 1.2, y, k, size=6.3, color=LANG_D, family=MONO)
        text(ax, dx0 + 1.8 + len(k) * 0.54, y, v, size=6.3, color=INK, family=MONO)
        ys.append(y)
    notes = [((0, 1), "Name and ISO code", f"the code also tags the joint model's input (<{code}>)"),
             ((2,), "Writing system", "Latin letters with extensions"),
             ((3,), "Diacritic inventory", f"the {len(c.diacritic_inventory)} marks shown below"),
             ((4,), "Source corpus", "afriadr here; mafand_mt for Ewe, Bambara and Twi"),
             ((5,), "Skeleton projection", "declared here; projection always runs (Section 3.4)"),
             ((6,), "Metrics to report", ", ".join(c.eval_metrics[:6]) + ",\n"
              + ", ".join(c.eval_metrics[6:]))]
    cx0 = 35.0
    for idx, title, body in notes:
        y = sum(ys[i] for i in idx) / len(idx)
        ax.add_patch(Circle((dx1, y), 0.5, color=LANG, zorder=5))
        ax.plot([dx1, cx0 - 0.8], [y, y], color=RULE, lw=0.8, zorder=1)
        if len(idx) == 2:
            ax.plot([cx0 - 0.8, cx0 - 0.8], [ys[idx[0]], ys[idx[1]]], color=RULE, lw=0.8, zorder=1)
        text(ax, cx0, y + 0.8, title, size=6.6, color=LANG_D, weight="bold")
        if "\n" in body:
            text(ax, cx0, y - 0.2, body, size=5.6, color=INK2, va="top")
        else:
            text(ax, cx0, y - 1.0, body, size=5.6, color=INK2)
    ty = top - doc_h - 3.0
    text(ax, dx0, ty, f"Diacritic inventory of {NAMES[code]}: {len(c.diacritic_inventory)} marks, "
         "read from the file", size=6.4, color=LANG_D, weight="bold")
    marks = c.diacritic_inventory
    g = 0.6
    tw = (W - 3.0 - (len(marks) - 1) * g) / len(marks)
    for i, m in enumerate(marks):
        mark_tile(ax, dx0 + i * (tw + g), ty - 9.0, m, LANG_T, LANG, LANG_D, w=tw, h=7.0)
    text(ax, dx0, ty - 11.2, "The files are checked for errors when they are loaded. In this "
         "version, run scripts still choose their loader directly.", size=5.4, color=MUTED)
    return fig
