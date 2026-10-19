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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper_figures"

spec = importlib.util.spec_from_file_location("make_paper_tables", ROOT / "scripts" / "make_paper_tables.py")
mpt = importlib.util.module_from_spec(spec)
sys.modules["make_paper_tables"] = mpt
spec.loader.exec_module(mpt)

dspec = importlib.util.spec_from_file_location("_paper_diagrams", ROOT / "scripts" / "_paper_diagrams.py")
diagrams = importlib.util.module_from_spec(dspec)
sys.modules["_paper_diagrams"] = diagrams
dspec.loader.exec_module(diagrams)
LANGS, NAMES, load = mpt.LANGS, mpt.NAMES, mpt.load

# Categorical slots in fixed order (dataviz reference palette, light mode). Text stays in ink.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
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
    save(diagrams.draw_workflow(), "figure1_workflow")


def fig2_config() -> None:
    save(diagrams.draw_config(ROOT / "configs" / "languages"), "figure2_config")


def fig3_size_vs_der(five: dict, three: dict) -> None:
    """Figure 3: DER per language against training-set size, each seed and the mean."""
    s = five["summary"]
    colors = dict(zip(mpt.by_der(s), [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], strict=True))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for lang in mpt.by_der(s):
        n = three["summary"][lang]["n_train"]
        vals = [v["der"] for v in s[lang]["per_seed"].values()]
        ax.scatter([n] * len(vals), vals, s=14, color=colors[lang], alpha=0.55, lw=0, zorder=3)
        m = s[lang]["projected"]["der"]["mean"]
        ax.scatter([n], [m], s=70, color=colors[lang], ec="white", lw=1.2, zorder=4)
        dx, ha = (-120, "right") if lang == "ibo" else (120, "left")
        ax.annotate(f"{label(lang)}\n{mt(m)}", (n, m), xytext=(n + dx, m), fontsize=7.2,
                    color=INK, va="center", ha=ha, textcoords="data")
    ax.set_xlim(1800, 7600)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Training sentences")
    ax.set_ylabel("DER (lower is better)")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.text(1850, 0.43, "large dot: mean of five seeds; small dots: single seeds", fontsize=7,
            color=MUTED, va="top")
    save(fig, "figure3_der_vs_size")


def mt(value: float) -> str:
    return mpt.num(value)


def fig4_joint(five: dict, extra: dict) -> None:
    """Figure 4: change in DER with one joint model, by language and by seed."""
    s, j = five["summary"], extra["joint_vs_separate"]
    order = mpt.by_der(s)
    colors = dict(zip(order, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], strict=True))
    seeds = sorted({p["seed"] for p in j["pairs"]})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8),
                                   gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.5})
    for row, lang in enumerate(order):
        m = statistics.mean(100 * p["relative"] for p in j["pairs"] if p["lang"] == lang)
        ax1.barh(row, m, height=0.55, color=colors[lang], zorder=2)
        ax1.text(m - 0.4, row, f"{m:+.1f}%", va="center", ha="right", fontsize=7.2, color=INK)
    ax1.axvline(0, color=INK_2, lw=0.9)
    ax1.set_yticks(range(len(order)), [label(g) for g in order])
    ax1.set_ylim(len(order) - 0.5, -0.5)
    ax1.set_xlim(-18, 1)
    ax1.set_xticks([-15, -10, -5, 0])
    ax1.set_xlabel("Change in DER (%), by language,\nmean of 3 seeds")
    ax1.grid(axis="y", visible=False)
    by_seed = j["der_paired"]["by_seed"]
    vals = [100 * by_seed[str(seed)]["mean_relative_difference"] for seed in seeds]
    ax2.bar(range(len(seeds)), vals, width=0.55, color=MUTED, zorder=2)
    for i, v in enumerate(vals):
        ax2.text(i, v - 0.3, f"{v:+.1f}%", ha="center", va="top", fontsize=7.2, color=INK)
    ax2.axhline(0, color=INK_2, lw=0.9)
    ax2.set_xticks(range(len(seeds)), [f"seed {seed}" for seed in seeds])
    ax2.set_ylim(-8, 0.8)
    ax2.set_ylabel("Change in DER (%)")
    ax2.set_xlabel("By seed, mean of 5 languages")
    ax2.grid(axis="x", visible=False)
    paired = j["der_paired"]
    fig.text(0.5, -0.12, f"Joint lower in {paired['joint_lower']} of {paired['n_pairs']} pairs. "
             f"Exact sign-flip p: {paired['exact_sign_flip_p_two_sided']:.4f} over pairs; "
             f"{paired['by_seed_exact_sign_flip_p_two_sided']:.2f} with the seed as unit (n = 3).",
             ha="center", fontsize=7, color=INK_2)
    save(fig, "figure4_joint_vs_separate")


def fig5_baselines(five: dict, extra: dict, bilstm: dict, llm: dict) -> None:
    """Figure 5: DER by approach, grouped bars with the range across seeds."""
    s, pairs = five["summary"], extra["joint_vs_separate"]["pairs"]
    order = mpt.by_der(s)
    runs = {
        "byt5": lambda g: [v["der"] for v in s[g]["per_seed"].values()],
        "joint": lambda g: [p["joint_der"] for p in pairs if p["lang"] == g],
        "bilstm": lambda g: [r["scores"]["der"] for r in bilstm["runs"][g].values()],
        "llm": lambda g: [llm[g]["scores"]["der"]],
    }
    approaches = [("byt5", "ByT5, per language (5 seeds)", BLUE),
                  ("joint", "ByT5, joint (3 seeds)", ORANGE),
                  ("bilstm", "BiLSTM-CRF (3 seeds)", AQUA),
                  ("llm", "Llama 3.3 70B, zero-shot (1 run)", YELLOW)]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    w = 0.2
    for i, g in enumerate(order):
        for k, (key, _, c) in enumerate(approaches):
            vals = runs[key](g)
            x = i + (k - 1.5) * w
            hatched = key == "llm"
            ax.bar(x, statistics.mean(vals), width=w * 0.92, color=c, zorder=2,
                   hatch="////" if hatched else None, ec="white" if hatched else None)
            if len(vals) > 1:
                ax.plot([x, x], [min(vals), max(vals)], color=INK, lw=0.9, zorder=3)
    ax.set_xticks(range(len(order)), [label(g) for g in order], fontsize=7.6)
    ax.set_ylabel("DER (lower is better)")
    ax.set_ylim(0, 0.95)
    ax.grid(axis="x", visible=False)
    handles = [mpl.patches.Patch(facecolor=c, edgecolor="white" if key == "llm" else c,
                                 hatch="////" if key == "llm" else None, label=name)
               for key, name, c in approaches]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2,
              fontsize=7.2)
    ax.text(-0.45, 0.93, "black lines: range across seeds; hatched: upper bound (Section 4.4)",
            fontsize=6.6, color=MUTED, ha="left", va="top")
    save(fig, "figure5_baselines")


def fig6_errors(err: dict) -> None:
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


def fig7_complexity(five: dict) -> None:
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
    fig2_config()
    fig3_size_vs_der(five, load("train_3seed.json"))
    fig4_joint(five, extra)
    fig5_baselines(five, extra, load("bilstm_crf_baseline_3seed.json"), llm)
    fig6_errors(load("error_analysis.json"))
    fig7_complexity(five)
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
