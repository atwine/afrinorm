# Paper figures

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
2026-10-19 at <https://link.springer.com/journal/10579/submission-guidelines>:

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

## Index

| Figure | Journal file | Section | What it shows |
|---|---|---|---|
| 1 | Fig1 | 3 System Design | How AfriNorm works. |
| 2 | Fig2 | 3.1 Adding a language | The configuration file for Ghomálá' (`configs/languages/bbj.yaml`), with each field explained. |
| 3 | Fig3 | 5.1 Five AfriADR languages | DER per language against the number of training sentences, ByT5-small, seeds 42 to 46. |
| 4 | Fig4 | 5.2 One model for all five languages | Change in DER when one joint model replaces five separate models, seeds 42 to 44. |
| 5 | Fig5 | 5.4 Comparison with other approaches | DER by approach and language. |
| 6 | Fig6 | 5.7 Where the errors fall | Where word errors fall, means of seeds 45 and 46. |
| 7 | Fig7 | 6 Diacritic Complexity and Difficulty | The four complexity measures against five-seed DER for the five AfriADR languages, with Spearman ρ and the exact two-sided p. |

### Figure 1 (journal file `Fig1`)

- Where: 3 System Design, `PAPER_DRAFT.md` line 164
- Shows: How AfriNorm works.
- Files: `figure1_workflow.pdf` (vector, 183 x 239 mm), `figure1_workflow.png` (2160 x 2820 px, 300 dpi)
- Drawn by: `fig1_workflow()` in `scripts/make_paper_figures.py`
- Reads: nothing (a diagram)
- Smallest text now: 4.8 pt. At final size: large format, 174 mm: scaled to 95%, smallest text 4.6 pt; small format, 119 mm: scaled to 65%, smallest text 3.1 pt.

### Figure 2 (journal file `Fig2`)

- Where: 3.1 Adding a language, `PAPER_DRAFT.md` line 175
- Shows: The configuration file for Ghomálá' (`configs/languages/bbj.yaml`), with each field explained.
- Files: `figure2_config.pdf` (vector, 183 x 127 mm), `figure2_config.png` (2160 x 1500 px, 300 dpi)
- Drawn by: `fig2_config()` in `scripts/make_paper_figures.py`
- Reads: `configs/languages/bbj.yaml`
- Smallest text now: 4.4 pt. At final size: large format, 174 mm: scaled to 95%, smallest text 4.2 pt; small format, 119 mm: scaled to 65%, smallest text 2.9 pt.

### Figure 3 (journal file `Fig3`)

- Where: 5.1 Five AfriADR languages, `PAPER_DRAFT.md` line 349
- Shows: DER per language against the number of training sentences, ByT5-small, seeds 42 to 46.
- Files: `figure3_der_vs_size.pdf` (vector, 137 x 83 mm), `figure3_der_vs_size.png` (1613 x 972 px, 300 dpi)
- Drawn by: `fig3_size_vs_der()` in `scripts/make_paper_figures.py`
- Reads: `results/train_5seed.json`, `results/train_3seed.json`
- Smallest text now: 7.0 pt. At final size: large format, 174 mm: fits, smallest text 7.0 pt; small format, 119 mm: scaled to 87%, smallest text 6.1 pt.

### Figure 4 (journal file `Fig4`)

- Where: 5.2 One model for all five languages, `PAPER_DRAFT.md` line 398
- Shows: Change in DER when one joint model replaces five separate models, seeds 42 to 44.
- Files: `figure4_joint_vs_separate.pdf` (vector, 172 x 77 mm), `figure4_joint_vs_separate.png` (2025 x 906 px, 300 dpi)
- Drawn by: `fig4_joint()` in `scripts/make_paper_figures.py`
- Reads: `results/train_5seed.json`, `results/extra_runs_summary.json`
- Smallest text now: 7.0 pt. At final size: large format, 174 mm: fits, smallest text 7.0 pt; small format, 119 mm: scaled to 69%, smallest text 4.9 pt.

### Figure 5 (journal file `Fig5`)

- Where: 5.4 Comparison with other approaches, `PAPER_DRAFT.md` line 441
- Shows: DER by approach and language.
- Files: `figure5_baselines.pdf` (vector, 155 x 84 mm), `figure5_baselines.png` (1823 x 987 px, 300 dpi)
- Drawn by: `fig5_baselines()` in `scripts/make_paper_figures.py`
- Reads: `results/train_5seed.json`, `results/extra_runs_summary.json`, `results/bilstm_crf_baseline_3seed.json`, `results/zeroshot_llm/zeroshot_llm_{lang}_ibnzterrell__Meta-Llama-3.3-70B-Instruct-AWQ-INT4.json`
- Smallest text now: 6.6 pt. At final size: large format, 174 mm: fits, smallest text 6.6 pt; small format, 119 mm: scaled to 77%, smallest text 5.1 pt.

### Figure 6 (journal file `Fig6`)

- Where: 5.7 Where the errors fall, `PAPER_DRAFT.md` line 570
- Shows: Where word errors fall, means of seeds 45 and 46.
- Files: `figure6_error_analysis.pdf` (vector, 164 x 85 mm), `figure6_error_analysis.png` (1930 x 1000 px, 300 dpi)
- Drawn by: `fig6_errors()` in `scripts/make_paper_figures.py`
- Reads: `results/error_analysis.json`, `results/train_5seed.json`
- Smallest text now: 6.4 pt. At final size: large format, 174 mm: fits, smallest text 6.4 pt; small format, 119 mm: scaled to 73%, smallest text 4.7 pt.

### Figure 7 (journal file `Fig7`)

- Where: 6 Diacritic Complexity and Difficulty, `PAPER_DRAFT.md` line 626
- Shows: The four complexity measures against five-seed DER for the five AfriADR languages, with Spearman ρ and the exact two-sided p.
- Files: `figure7_complexity.pdf` (vector, 181 x 52 mm), `figure7_complexity.png` (2139 x 613 px, 300 dpi)
- Drawn by: `fig7_complexity()` in `scripts/make_paper_figures.py`
- Reads: `results/train_5seed.json`
- Smallest text now: 6.8 pt. At final size: large format, 174 mm: scaled to 96%, smallest text 6.5 pt; small format, 119 mm: scaled to 66%, smallest text 4.5 pt.
