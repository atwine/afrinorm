# Where the paper's numbers come from

Section 8.1 of the paper points here. Every table and figure in the paper is written by a script
from files in `results/` (and, for Figures 1 and 2, from `configs/languages/`). This file lists,
for each table, figure and number quoted in the text, the script that produces it and the files
it reads.

Numbering follows the Word manuscript (`build/AfriNorm_paper_draft_2026-10-20.docx`) as of
2026-10-27. Output file names keep their older names (for example, Table 5 is
`table3_baselines.md`), and `PAPER_DRAFT.md` keeps the older numbering until it is synced with
the Word file.

To rebuild every table and figure:

```
python scripts/make_paper_tables.py
python scripts/make_paper_figures.py
```

`tests/test_paper_tables.py` fails if a committed table differs from what the script writes.

## Tables

All tables are written by `scripts/make_paper_tables.py` into `paper_tables/`.

| Paper | Section | Output file | Function | Reads (in `results/`) |
|---|---|---|---|---|
| Table 1 | 4.1 | `table1_data.md` | `t1_data` | `train_3seed.json` |
| Table 2 | 5.1 | `table2_main.md` | `t2_main` | `train_5seed.json` |
| Table 3 | 5.2 | `table_joint.md` | `t_joint` | `train_5seed.json`, `extra_runs_summary.json` |
| Table 4 | 5.3 | `table_byt5_base.md` | `t_base` | `extra_runs_summary.json` |
| Table 5 | 5.4 | `table3_baselines.md` | `t3_baselines` | `train_5seed.json`, `extra_runs_summary.json`, `bilstm_crf_baseline_3seed.json`, `zeroshot_llm/` |
| Table 6 | 5.5 | `table4_calibration.md` | `t4_calibration` | `reproduce_ayoola_yad.json`, `reproduce_ayoola_yad_nfd.json` |
| Table 7 | 5.6 | `table_ewe.md` | `t_ewe` | `extra_runs_summary.json`; lower part also `train_ext.json` and `gpu/0003-ewe-5ep/result.json` |
| Table 8 | 5.6 | `table_coverage.md` | `t_coverage` | `mafand_diacritic_coverage.json` |
| Table B1 | Appendix B | `appendix_b_all_metrics.md` | `tb_appendix` | `train_5seed.json` |
| Table E1 | Appendix E | `appendix_projection.md` | `t_projection` | `projection_on_off.json` |
| Table F1 | Appendix F | `appendix_error_analysis.md` | `t_errors` | `error_analysis.json` |
| Table G1 | Appendix G | `table5_complexity.md` | `t5_complexity` | `train_5seed.json` (its `complexity_vs_der_mean` block) |

The tables in Appendices A and C are settings and a prompt, written by hand.

## Figures

All figures are drawn by `scripts/make_paper_figures.py` into `paper_figures/`, as a PDF and a
PNG each. `paper_figures/README.md` has more detail on each figure and the journal's artwork
rules.

| Paper | Section | Output file | Function | Reads |
|---|---|---|---|---|
| Figure 1 | 3 | `figure1_workflow` | `fig1_workflow` (drawing in `scripts/_paper_diagrams.py`) | `results/gpu/0004-seeds-45-46/predictions/yor_seed45.jsonl` for the Yorùbá example |
| Figure 2 | 3.1 | `figure2_config` | `fig2_config` | `configs/languages/bbj.yaml` |
| Figure 3 | 5.1 | `figure3_der_vs_size` | `fig3_size_vs_der` | `results/train_5seed.json`, `results/train_3seed.json` |
| Figure 4 | 5.2 | `figure4_joint_vs_separate` | `fig4_joint` | `results/train_5seed.json`, `results/extra_runs_summary.json` |
| Figure 5 | 5.4 | `figure5_baselines` | `fig5_baselines` | `results/train_5seed.json`, `results/extra_runs_summary.json`, `results/bilstm_crf_baseline_3seed.json`, `results/zeroshot_llm/` |
| Figure 6 | 5.7 | `figure6_error_analysis` | `fig6_errors` | `results/error_analysis.json`, `results/train_5seed.json` |
| Figure G1 | Appendix G | `figure7_complexity` | `fig7_complexity` | `results/train_5seed.json` |

## Numbers quoted in the text

| Number | Where | Results file | Written by |
|---|---|---|---|
| Share of AfriADR training sentences that carry a mark (94.9% to 99.8%) | Table 8 caption | `results/afriadr_diacritic_coverage.json` | `scripts/afriadr_diacritic_coverage.py` |
| Diacritic coverage of the MAFAND-MT splits | 5.6, Table 8 | `results/mafand_diacritic_coverage.json` | `scripts/mafand_diacritic_coverage.py` |
| Word groups and where the errors fall | 5.7, Appendix F | `results/error_analysis.json` | `scripts/error_analysis.py` |
| Language tags in the joint model's output | 5.2 | `results/joint_tag_leak.json` | `scripts/joint_tag_leak_check.py` |
| Sentences cut at 511 bytes, and the effect on DER | 3.3, 6.1 | `results/length_cut_effect.json` | `scripts/length_cut_effect.py` |
| Test references with a repeated three-byte sequence (89% to 98%) | 4.3 | `results/ngram_constraint_audit.json` | `scripts/ngram_constraint_audit.py` |
| DER of earlier single runs rescored without the repeat setting (55% to 82% lower) | 4.3 | `results/rescore_no_ngram.json` | transcribed from `PHASE1_TRAINING_RESULTS.md`; see the file's `_provenance` |
| CER with and without skeleton projection | Appendix E | `results/projection_on_off.json` | `scripts/projection_on_off.py` |
| Training time per seed by language | Appendix A | `results/train_3seed.json` | `scripts/aggregate_seeds.py` |
| Joint and ByT5-base run times | Appendix A | `results/extra_runs_summary.json` | `scripts/summarize_extra_runs.py` |

## Numbers read or added up by hand

Section 8.1 names three sets of numbers that no script writes. They were read or added up by hand
from the run records in `results/`: the training times in Section 5.2, the earlier single-run
correlations in Appendix G, and the compute totals in Section 8.4.
