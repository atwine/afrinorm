"""Write every table of the paper from the files in results/, so no number in the
paper is typed by hand. Output: paper_tables/<name>.md, one Markdown table per file.

The paper copies these tables; tests/test_paper_tables.py fails when a committed
table no longer matches what this script produces from results/ (a result changed
or a table was edited by hand).

Number style (the draft's own): values below 0.1 get four decimals, others three;
BLEU and ChrF get two. A standard deviation gets the same decimals as its mean,
plus more if needed so that it never rounds to zero.

Run from the repo root:
    python scripts/make_paper_tables.py
"""

from __future__ import annotations

import json
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "paper_tables"
LANGS = ("ibo", "wol", "yor", "fon", "bbj")
NAMES = {"ibo": "Igbo", "wol": "Wolof", "yor": "Yorùbá", "fon": "Fon", "bbj": "Ghomálá'"}
WIDE_METRICS = ("bleu", "chrf")


def load(relative: str) -> dict:
    return json.loads((RESULTS / relative).read_text(encoding="utf-8"))


def decimals(value: float, metric: str = "") -> int:
    if metric in WIDE_METRICS:
        return 2
    return 4 if abs(value) < 0.1 else 3


def fixed(value: float, places: int) -> str:
    """Round half up on the shortest decimal form of the value (0.3485 -> 0.349), not on its
    binary approximation, which Python's own formatting rounds down (0.3485 -> 0.348)."""
    quantum = Decimal(1).scaleb(-places)
    return str(Decimal(repr(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def num(value: float, metric: str = "") -> str:
    return fixed(value, decimals(value, metric))


def pm(mean: float, std: float, metric: str = "") -> str:
    places = decimals(mean, metric)
    std_places = places
    while std > 0 and Decimal(fixed(std, std_places)) == 0 and std_places < 6:
        std_places += 1
    return f"{fixed(mean, places)} $\\pm$ {fixed(std, std_places)}"


def lang_cell(lang: str) -> str:
    return f"{NAMES[lang]} (`{lang}`)"


def table(header: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def by_der(summary: dict) -> list[str]:
    return sorted(LANGS, key=lambda lang: summary[lang]["projected"]["der"]["mean"])


def t1_data(three: dict) -> str:
    s = three["summary"]
    order = sorted(LANGS, key=lambda lang: -s[lang]["n_train"])
    rows = [[lang_cell(lang), f"{s[lang]['n_train']:,}", f"{s[lang]['n_validation']:,}",
             f"{s[lang]['n_test']:,}"] for lang in order]
    return table(["Language", "Train", "Validation", "Test"], rows)


def t2_main(five: dict) -> str:
    s = five["summary"]
    rows = []
    for lang in by_der(s):
        p = s[lang]["projected"]
        rows.append([lang_cell(lang), pm(p["der"]["mean"], p["der"]["std"]),
                     pm(p["cer"]["mean"], p["cer"]["std"]),
                     pm(p["diacritic_f1"]["mean"], p["diacritic_f1"]["std"]),
                     fixed(p['skeleton_violation_rate']['mean'], 3)])
    return table(["Language", "DER", "CER", "Diacritic F1", "SVR"], rows)


def t3_baselines(five: dict, extra: dict, bilstm: dict, llm: dict) -> str:
    s, joint = five["summary"], extra["joint_vs_separate"]["by_language"]
    rows = []
    for lang in by_der(s):
        b = [run["scores"]["der"] for run in bilstm["runs"][lang].values()]
        j = joint[lang]["der"]["joint"]
        sc = llm[lang]["scores"]
        rows.append([lang_cell(lang), pm(s[lang]["projected"]["der"]["mean"], s[lang]["projected"]["der"]["std"]),
                     pm(j["mean"], j["std"]), pm(statistics.mean(b), statistics.stdev(b)),
                     num(sc["der"]), fixed(sc['skeleton_violation_rate'], 2),
                     fixed(sc['diacritic_precision'], 2)])
    return table(["Language", "ByT5, per language (5 seeds)", "ByT5, joint (3 seeds)",
                  "BiLSTM-CRF (3 seeds)", "Zero-shot Llama 3.3 70B (4-bit)", "LLM SVR",
                  "LLM diacritic precision"], rows)


def t_joint(five: dict, extra: dict) -> str:
    j = extra["joint_vs_separate"]
    rows = []
    for lang in by_der(five["summary"]):
        e = j["by_language"][lang]
        sep, jo = e["der"]["separate_same_seeds"], e["der"]["joint"]
        rows.append([lang_cell(lang), pm(sep["mean"], sep["std"]), pm(jo["mean"], jo["std"]),
                     f"{(jo['mean'] - sep['mean']) / sep['mean']:+.1%}",
                     f"{num(e['cer']['separate_same_seeds']['mean'])} / {num(e['cer']['joint']['mean'])}",
                     (fixed(e['diacritic_f1']['separate_same_seeds']['mean'], 3) + " / "
                      + fixed(e['diacritic_f1']['joint']['mean'], 3))])
    paired = j["der_paired"]
    note = (f"\nJoint DER lower in {paired['joint_lower']} of {paired['n_pairs']} language-seed pairs "
            f"(mean relative change {paired['mean_relative_difference']:+.1%}). Exact sign-flip p over "
            f"the pairs: {fixed(paired['exact_sign_flip_p_two_sided'], 4)}; with the seed as the unit "
            f"(n=3): {fixed(paired['by_seed_exact_sign_flip_p_two_sided'], 2)}.\n")
    return table(["Language", "DER, separate (seeds 42-44)", "DER, joint (seeds 42-44)", "Change",
                  "CER separate / joint", "F1 separate / joint"], rows) + note


def t4_calibration(cal: dict, nfd: dict) -> str:
    rows = []
    for metric, label in (("wer", "WER"), ("wder", "WDER"), ("bleu", "BLEU"), ("chrf", "ChrF"),
                          ("cer", "CER"), ("der", "DER")):
        c = cal["comparison"][metric]
        ours = fixed(c['afrinorm'], 1 if metric in WIDE_METRICS else 3)
        pub = fixed(c['published'], 1 if metric in WIDE_METRICS else 3)
        nfd_cell = fixed(nfd['by_normalization_form']['NFD'][metric], 3) \
            if metric in nfd["by_normalization_form"]["NFD"] else "—"
        rows.append([label, ours, nfd_cell, pub, "Yes" if c["within_tolerance"] else "No"])
    return table(["Metric", "This harness (NFC)", "This harness (NFD)", "Published", "Within 10%?"],
                 rows)


def t5_complexity(five: dict) -> str:
    c, s = five["complexity_vs_der_mean"], five["summary"]
    rows = [[f"`{lang}`", num(s[lang]["projected"]["der"]["mean"]),
             *(fixed(c[m]['values'][lang], 3) for m in ("RS", "DTS", "DSS", "density"))]
            for lang in by_der(s)]
    rows.append(["Spearman ρ vs DER", "", *(f"{c[m]['spearman_vs_der']:+.1f}"
                                          for m in ("RS", "DTS", "DSS", "density"))])
    rows.append(["Exact p (two-sided)", "", *(fixed(c[m]['exact_two_sided_p'], 3)
                                            for m in ("RS", "DTS", "DSS", "density"))])
    return table(["Language", "DER (5 seeds)", "RS", "DTS", "DSS", "Density"], rows)


def t_ewe(extra: dict, ext5_loss: dict, ext5_cer: dict) -> str:
    e = extra["ewe_10_epochs_three_seeds"]
    rows = [[f"Seed {seed}", num(v["der"]), num(v["cer"]), fixed(v['diacritic_f1'], 3)]
            for seed, v in sorted(e["per_seed"].items(), key=lambda kv: int(kv[0]))]
    rows.append(["Mean $\\pm$ std", pm(e["der"]["mean"], e["der"]["std"]),
                 pm(e["cer"]["mean"], e["cer"]["std"]),
                 pm(e["diacritic_f1"]["mean"], e["diacritic_f1"]["std"])])
    seeds_table = table(["Ewe, 10 epochs, CER selection", "DER", "CER", "Diacritic F1"], rows)
    seed42 = e["per_seed"]["42"] if "42" in e["per_seed"] else e["per_seed"][42]
    abl = [["5 epochs, selected by loss", num(ext5_loss["der"]), num(ext5_loss["cer"]),
            fixed(ext5_loss['diacritic_f1'], 3)],
           ["5 epochs, selected by CER", num(ext5_cer["der"]), num(ext5_cer["cer"]),
            fixed(ext5_cer['diacritic_f1'], 3)],
           ["10 epochs, selected by CER", num(seed42["der"]), num(seed42["cer"]),
            fixed(seed42['diacritic_f1'], 3)]]
    return seeds_table + "\n" + table(["Ewe ablation (seed 42)", "DER", "CER", "Diacritic F1"], abl)


def t_base(extra: dict) -> str:
    b = extra["byt5_base_vs_small_yor"]
    rows = [[label, *(pm(b[m][key]["mean"], b[m][key]["std"]) for m in ("der", "cer", "diacritic_f1"))]
            for label, key in (("ByT5-small (5 seeds)", "byt5_small_5_seeds"),
                               ("ByT5-base (3 seeds)", "byt5_base"))]
    return table(["Yorùbá (`yor`)", "DER", "CER", "Diacritic F1"], rows)


def tb_appendix(five: dict) -> str:
    s = five["summary"]
    cols = (("wer", "WER"), ("wder", "WDER"), ("bleu", "BLEU"), ("chrf", "ChrF"),
            ("diacritic_precision", "Diacritic precision"), ("diacritic_recall", "Diacritic recall"))
    rows = [[lang_cell(lang), *(pm(s[lang]["projected"][m]["mean"], s[lang]["projected"][m]["std"], m)
                                 for m, _ in cols)] for lang in by_der(s)]
    return table(["Language", *(label for _, label in cols)], rows)


def t_projection(proj: dict) -> str:
    rows = []
    for lang in LANGS:
        seeds = proj["languages"][lang]["seeds"].values()

        def mean_of(variant: str, metric: str, seeds=seeds) -> float:
            return statistics.mean(s[variant][metric] for s in seeds)
        ref_ws = proj["languages"][lang]["whitespace_in_reference"].get("U+00A0", 0)
        rows.append([lang_cell(lang), num(mean_of("projected", "cer")),
                     num(mean_of("unprojected", "cer")),
                     num(mean_of("projected", "cer_whitespace_collapsed")),
                     num(mean_of("unprojected", "cer_whitespace_collapsed")), f"{ref_ws:,}"])
    return table(["Language", "CER, projected", "CER, unprojected",
                  "CER projected, whitespace collapsed", "CER unprojected, whitespace collapsed",
                  "U+00A0 in test references"], rows) + "\nMeans of seeds 45 and 46.\n"


def t_errors(err: dict) -> str:
    rows = []
    for lang in LANGS:
        seeds = list(err["languages"][lang]["seeds"].values())

        def mean_of(group: str, field: str, seeds=seeds) -> float:
            return statistics.mean(s["word_level"]["groups"][group][field] for s in seeds)
        non_majority = statistics.mean(
            s["word_level"]["ambiguous_detail"]["share_of_ambiguous_words_needing_a_non_majority_spelling"]
            for s in seeds)
        def correct(kind: str, seeds=seeds) -> float:
            return statistics.mean(s["word_level"]["ambiguous_detail"][f"reference_is_{kind}_and_correct"]
                                   / s["word_level"]["ambiguous_detail"][f"reference_is_{kind}"]
                                   for s in seeds)
        rows.append([lang_cell(lang),
                     *(f"{mean_of(g, 'share_of_words'):.0%} / {mean_of(g, 'error_rate'):.1%}"
                       for g in ("unseen", "one_form", "ambiguous")),
                     f"{mean_of('ambiguous', 'share_of_all_errors'):.0%}", f"{non_majority:.0%}",
                     f"{correct('most_frequent'):.1%} / {correct('other'):.1%}"])
    return table(["Language", "Unseen: share / error rate", "One spelling: share / error rate",
                  "Several spellings: share / error rate", "Share of errors on several-spelling words",
                  "Several-spelling words needing a non-majority spelling",
                  "Correct when the reference is the most frequent / a less frequent spelling"], rows) + \
        "\nMeans of seeds 45 and 46. Word = whitespace token (see scripts/error_analysis.py).\n"


def t_coverage(cov: dict) -> str:
    names = {"ewe": "Ewe (`ewe`)", "bam": "Bambara (`bam`)", "twi": "Twi (`twi`)"}
    rows = []
    for lang in ("ewe", "bam", "twi"):
        tr, te = cov["summary"][lang]["train"], cov["summary"][lang]["test"]
        rows.append([names[lang], f"{tr['n_sentences']:,}", f"{tr['fraction_sentences_with_marks']:.1%}",
                     f"{tr['n_marked_letters']:,}", f"{te['n_sentences']:,}",
                     f"{te['fraction_sentences_with_marks']:.1%}"])
    return table(["Language (MAFAND-MT)", "Train sentences", "Train: share with a mark",
                  "Train: marked letters", "Test sentences", "Test: share with a mark"], rows)


def build() -> dict[str, str]:
    five, extra = load("train_5seed.json"), load("extra_runs_summary.json")
    llm = {lang: load(f"zeroshot_llm/zeroshot_llm_{lang}_ibnzterrell__Meta-Llama-3.3-70B-Instruct-AWQ-INT4.json")
           for lang in LANGS}
    ext5_loss = load("train_ext.json")["summary"]["ewe"]["after"]
    ext5_cer = load("gpu/0003-ewe-5ep/result.json")["summary"]["ewe"]["after"]
    return {
        "table1_data": t1_data(load("train_3seed.json")),
        "table2_main": t2_main(five),
        "table3_baselines": t3_baselines(five, extra, load("bilstm_crf_baseline_3seed.json"), llm),
        "table4_calibration": t4_calibration(load("reproduce_ayoola_yad.json"),
                                             load("reproduce_ayoola_yad_nfd.json")),
        "table5_complexity": t5_complexity(five),
        "table_joint": t_joint(five, extra),
        "table_ewe": t_ewe(extra, ext5_loss, ext5_cer),
        "table_byt5_base": t_base(extra),
        "table_coverage": t_coverage(load("mafand_diacritic_coverage.json")),
        "appendix_b_all_metrics": tb_appendix(five),
        "appendix_projection": t_projection(load("projection_on_off.json")),
        "appendix_error_analysis": t_errors(load("error_analysis.json")),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, text in build().items():
        (OUT / f"{name}.md").write_text(text, encoding="utf-8")
        print(f"wrote paper_tables/{name}.md")


if __name__ == "__main__":
    main()
