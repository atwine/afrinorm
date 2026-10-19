"""Draw the paper's figures from results/.

Every number comes from the same result files as scripts/make_paper_tables.py, read through
its loaders. Some figures compute their own means from those files, so a figure is not
checked against its table by any test. Writes a PNG (300 dpi, for the HTML reading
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


def fig6_errors(err: dict, five: dict) -> None:
    """Figure 6: word errors by word group, one block chart per language (area = errors)."""
    order = mpt.by_der(five["summary"])
    colors = dict(zip(order, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], strict=True))
    violet = "#6250d6"
    groups = (("unseen", "unseen in training", "#c9c7c1"),
              ("one_form", "one spelling in training", "#9d9b95"),
              ("ambiguous", "several spellings in training", violet))

    def mean(lang: str, key: str, field: str) -> float:
        return statistics.mean(sd["word_level"]["groups"][key][field]
                               for sd in err["languages"][lang]["seeds"].values())

    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.3})
    for ax, lang in zip(axes, order, strict=True):
        left = 0.0
        for key, _, color in groups:
            width, height = mean(lang, key, "share_of_words"), mean(lang, key, "error_rate")
            ax.bar(left, height, width=width, align="edge", color=color, ec="white", lw=1.0, zorder=2)
            if key == "ambiguous":
                ax.text(left + width / 2, height + 0.02, f"{height:.0%}", ha="center", va="bottom",
                        fontsize=6.6, color=violet)
            left += width
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.6)
        ax.set_xticks([0, 1], ["0", "100%"], fontsize=6.4)
        ax.set_title(label(lang), fontsize=7.4, color=colors[lang])
        ax.grid(visible=False)
    axes[0].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Error rate within the group")
    fig.text(0.5, -0.04, "Bar width: share of test words in the group. Bar height: its error "
             "rate. Bar area: its share of all errors.", ha="center", fontsize=7, color=INK_2)
    fig.legend(handles=[mpl.patches.Patch(color=c, label=n) for _, n, c in groups],
               loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=6.8)
    save(fig, "figure6_error_analysis")


def fig7_complexity(five: dict) -> None:
    """Figure 7: DSS against DER in a large panel, the other three measures in small ones."""
    c, s = five["complexity_vs_der_mean"], five["summary"]
    order = mpt.by_der(s)
    colors = dict(zip(order, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], strict=True))
    names = {"DSS": "DSS (bits)", "DTS": "DTS (bits)", "RS": "RS (bits)", "density": "Density"}
    measures = sorted(names, key=lambda k: -c[k]["spearman_vs_der"])

    def stat(key: str) -> str:
        return f"ρ = {c[key]['spearman_vs_der']:+.1f}, p = {c[key]['exact_two_sided_p']:.2f}"

    def points(ax, key: str, size: float) -> None:
        for lang in order:
            ax.scatter(c[key]["values"][lang], s[lang]["projected"]["der"]["mean"], s=size,
                       color=colors[lang], ec="white", lw=0.9, zorder=3)
        ax.margins(x=0.22, y=0.12)

    fig = plt.figure(figsize=(7.2, 3.0))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], wspace=0.35, hspace=0.9)
    main = fig.add_subplot(grid[:, 0])
    top = measures[0]
    points(main, top, 60)
    for lang in order:
        main.annotate(label(lang), (c[top]["values"][lang], s[lang]["projected"]["der"]["mean"]),
                      xytext=(7, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    main.set_xlabel(names[top])
    main.set_ylabel("DER (mean of 5 seeds)")
    main.set_title(f"Strongest association: {stat(top)}", fontsize=7.8, color=INK, loc="left")
    main.margins(x=0.35)
    for row, key in enumerate(measures[1:]):
        ax = fig.add_subplot(grid[row, 1])
        points(ax, key, 30)
        ax.set_ylim(main.get_ylim())
        ax.set_yticks([0.1, 0.3])
        ax.set_title(f"{names[key].split(' (')[0]}: {stat(key)}", fontsize=7, color=INK, loc="left")
        ax.tick_params(labelsize=6.4)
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
    fig6_errors(load("error_analysis.json"), five)
    fig7_complexity(five)
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
