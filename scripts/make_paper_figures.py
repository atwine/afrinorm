"""Draw the paper's figures from results/.

Every number comes from the same result files as scripts/make_paper_tables.py, through its
loaders, so a figure and its table cannot disagree. Writes a PNG (300 dpi, for the HTML reading
copy) and a PDF (vector, for the journal) per figure into paper_figures/.

Usage: python scripts/make_paper_figures.py
Needs matplotlib (pip install -e .[paper]).
"""

from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper_figures"

spec = importlib.util.spec_from_file_location("make_paper_tables", ROOT / "scripts" / "make_paper_tables.py")
mpt = importlib.util.module_from_spec(spec)
sys.modules["make_paper_tables"] = mpt
spec.loader.exec_module(mpt)
LANGS, NAMES, load = mpt.LANGS, mpt.NAMES, mpt.load

# Categorical slots in fixed order (dataviz reference palette, light mode). Text stays in ink.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def label(lang: str) -> str:
    return f"{NAMES[lang]} ({lang})"


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def fig1_workflow() -> None:
    stages = [
        ("Data", "AfriADR:\n5 languages\nMAFAND-MT:\nEwe, Bambara, Twi"),
        ("Add a language", "one config file\n+ a data loader\n+ coverage audit"),
        ("Fine-tune", "ByT5, per language\nor one joint model\nwith a <lang> tag"),
        ("Restore", "greedy decoding\n+ skeleton\nprojection"),
        ("Evaluate", "one harness\n9 metrics\n5 seeds"),
        ("Release", "code, configs,\nresults, models\n(planned)"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 1.75))
    ax.set_axis_off()
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1)
    w, h = 0.9, 0.78
    for i, (title, body) in enumerate(stages):
        x = i + (1 - w) / 2
        accent = BLUE if i in (2, 3) else MUTED
        ax.add_patch(FancyBboxPatch((x, 0.11), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    linewidth=0.9, edgecolor=accent, facecolor="white"))
        ax.add_patch(FancyBboxPatch((x, 0.11 + h - 0.2), w, 0.2,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    linewidth=0, facecolor="#eef4fc" if i in (2, 3) else "#f2f1ee"))
        ax.text(i + 0.5, 0.11 + h - 0.1, title, ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=INK)
        ax.text(i + 0.5, 0.11 + (h - 0.2) / 2, body, ha="center", va="center", fontsize=5.9,
                color=INK_2, linespacing=1.4)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.005, 0.5), (x + 1 - 0.005, 0.5),
                                         arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
                                         color=INK_2))
    save(fig, "figure1_workflow")


def fig2_main(five: dict) -> None:
    s = five["summary"]
    order = mpt.by_der(s)
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    for row, lang in enumerate(order):
        seeds = [v["der"] for v in s[lang]["per_seed"].values()]
        mean = s[lang]["projected"]["der"]["mean"]
        ax.scatter(seeds, [row] * len(seeds), s=22, color=BLUE, alpha=0.55, linewidths=0, zorder=3)
        ax.scatter([mean], [row], s=110, marker="|", color=INK, linewidths=1.6, zorder=4)
        ax.text(max(seeds) + 0.008, row, mt(mean), ha="left", va="center", fontsize=7.2, color=INK)
    ax.set_yticks(range(len(order)), [label(lang) for lang in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(0, 0.42)
    ax.set_xlabel("DER (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=22, color=BLUE, alpha=0.55, linewidths=0, label="one seed (42–46)")
    ax.scatter([], [], s=80, marker="|", color=INK, linewidths=1.6, label="mean of five seeds")
    ax.legend(loc="upper right", handletextpad=0.3)
    save(fig, "figure3_main_der")


def mt(value: float) -> str:
    return mpt.num(value)


def fig3_joint(five: dict, extra: dict) -> None:
    pairs = extra["joint_vs_separate"]["pairs"]
    order = mpt.by_der(five["summary"])
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.axvline(0, color=INK_2, linewidth=0.8, zorder=2)
    markers = {42: "o", 43: "s", 44: "D"}
    for row, lang in enumerate(order):
        rel = [p for p in pairs if p["lang"] == lang]
        for p in rel:
            ax.scatter(100 * p["relative"], row, s=30, marker=markers[p["seed"]], color=ORANGE,
                       edgecolors="white", linewidths=0.8, zorder=3)
        m = statistics.mean(p["relative"] for p in rel)
        ax.text(100 * m, row - 0.3, f"{100 * m:+.1f}%", ha="center", va="bottom", fontsize=7.2,
                color=INK)
    ax.set_yticks(range(len(order)), [label(lang) for lang in order])
    ax.set_ylim(len(order) - 0.5, -0.8)
    ax.set_xlabel("Change in DER, joint model against separate models (%)")
    ax.grid(axis="y", visible=False)
    for seed, mk in markers.items():
        ax.scatter([], [], s=30, marker=mk, color=ORANGE, edgecolors="white", label=f"seed {seed}")
    ax.legend(loc="upper left", handletextpad=0.2, ncol=3, columnspacing=0.8)
    ax.text(0.4, len(order) - 0.62, "joint worse →", fontsize=7, color=INK_2, ha="left")
    ax.text(-0.4, len(order) - 0.62, "← joint better", fontsize=7, color=INK_2, ha="right")
    save(fig, "figure4_joint_vs_separate")


def fig4_baselines(five: dict, extra: dict, bilstm: dict, llm: dict) -> None:
    s, joint = five["summary"], extra["joint_vs_separate"]["by_language"]
    order = mpt.by_der(s)
    series = [
        ("ByT5, per language (5 seeds)", BLUE, "o", lambda g: s[g]["projected"]["der"]["mean"]),
        ("ByT5, joint (3 seeds)", ORANGE, "s", lambda g: joint[g]["der"]["joint"]["mean"]),
        ("BiLSTM-CRF (3 seeds)", AQUA, "^",
         lambda g: statistics.mean(r["scores"]["der"] for r in bilstm["runs"][g].values())),
        ("Zero-shot Llama 3.3 70B (4-bit)", YELLOW, "D", lambda g: llm[g]["scores"]["der"]),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    offsets = (-0.24, -0.08, 0.08, 0.24)
    for (name, color, mk, value), off in zip(series, offsets, strict=True):
        ax.scatter([value(g) for g in order], [r + off for r in range(len(order))], s=30, marker=mk,
                   color=color, edgecolors="white", linewidths=0.8, zorder=3, label=name)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1.0"])
    ax.minorticks_off()
    ax.set_xlim(0.04, 1.1)
    ax.set_yticks(range(len(order)), [label(g) for g in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("DER, log scale (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, handletextpad=0.3)
    save(fig, "figure5_baselines")


def fig5_errors(err: dict) -> None:
    groups = (("unseen", "unseen in training", MUTED), ("one_form", "one spelling in training", AQUA),
              ("ambiguous", "several spellings in training", ORANGE))
    order = ("ibo", "wol", "yor", "fon", "bbj")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.35, 1]})

    def mean(lang: str, getter) -> float:
        return statistics.mean(getter(sd) for sd in err["languages"][lang]["seeds"].values())

    for row, lang in enumerate(order):
        left = 0.0
        for key, _, color in groups:
            share = mean(lang, lambda sd, k=key: sd["word_level"]["groups"][k]["share_of_all_errors"])
            ax1.barh(row, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2)
            if share > 0.08:
                ax1.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                         fontsize=7, color="white" if key != "one_form" else INK)
            left += share
    ax1.set_yticks(range(len(order)), [label(g) for g in order])
    ax1.set_ylim(len(order) - 0.5, -0.5)
    ax1.set_xlim(0, 1)
    ax1.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax1.set_xlabel("Share of word errors, by how the word appeared in training")
    ax1.grid(visible=False)
    ax1.legend(handles=[mpl.patches.Patch(color=c, label=n) for _, n, c in groups],
               loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7,
               handlelength=1.0, columnspacing=0.8)

    def detail(sd: dict) -> dict:
        return sd["word_level"]["ambiguous_detail"]

    for row, lang in enumerate(order):
        majority = mean(lang, lambda sd: detail(sd)["reference_is_most_frequent_and_correct"]
                        / detail(sd)["reference_is_most_frequent"])
        other = mean(lang, lambda sd: detail(sd)["reference_is_other_and_correct"]
                     / detail(sd)["reference_is_other"])
        ax2.plot([other, majority], [row, row], color=GRID, linewidth=2, zorder=2)
        ax2.scatter([majority], [row], s=30, color=BLUE, zorder=3, edgecolors="white", linewidths=0.8)
        ax2.scatter([other], [row], s=30, color=ORANGE, marker="D", zorder=3, edgecolors="white",
                    linewidths=0.8)
    ax2.set_yticks(range(len(order)), [""] * len(order))
    ax2.set_ylim(len(order) - 0.5, -0.5)
    ax2.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax2.set_xlabel("Several-spelling words restored correctly")
    ax2.grid(axis="y", visible=False)
    ax2.scatter([], [], s=30, color=BLUE, label="correct spelling is the most frequent one")
    ax2.scatter([], [], s=30, color=ORANGE, marker="D", label="correct spelling is a less frequent one")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=1, fontsize=7,
               handletextpad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "figure6_error_analysis")


def fig6_complexity(five: dict) -> None:
    c, s = five["complexity_vs_der_mean"], five["summary"]
    metrics = (("RS", "RS"), ("DTS", "DTS"), ("DSS", "DSS"), ("density", "Diacritic density"))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True)
    nudge = {"ibo": (4, -9), "wol": (4, 3), "yor": (-4, 4), "fon": (4, -9), "bbj": (-4, 3)}
    for ax, (key, title) in zip(axes, metrics, strict=True):
        for lang in LANGS:
            x, y = c[key]["values"][lang], s[lang]["projected"]["der"]["mean"]
            ax.scatter(x, y, s=26, color=BLUE, edgecolors="white", linewidths=0.8, zorder=3)
            dx, dy = nudge[lang]
            ax.annotate(lang, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8,
                        color=INK, ha="right" if dx < 0 else "left")
        ax.set_title(f"{title}\nρ = {c[key]['spearman_vs_der']:+.1f}, p = {c[key]['exact_two_sided_p']:.2f}",
                     color=INK, fontsize=8)
        ax.margins(x=0.25, y=0.15)
    axes[0].set_ylabel("DER (5 seeds)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "figure7_complexity")


def main() -> None:
    five, extra = load("train_5seed.json"), load("extra_runs_summary.json")
    llm = {lang: load(f"zeroshot_llm/zeroshot_llm_{lang}_ibnzterrell__Meta-Llama-3.3-70B-Instruct-AWQ-INT4.json")
           for lang in LANGS}
    fig1_workflow()
    fig2_main(five)
    fig3_joint(five, extra)
    fig4_baselines(five, extra, load("bilstm_crf_baseline_3seed.json"), llm)
    fig5_errors(load("error_analysis.json"))
    fig6_complexity(five)
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
