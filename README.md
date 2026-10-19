<p align="center">
  <img src="docs/assets/logo.svg" alt="AfriNorm" width="120">
</p>

<h1 align="center">AfriNorm</h1>

<p align="center">
  Diacritic restoration for African languages — one toolkit whose shared code every new language reuses unchanged.
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch&logoColor=white"></a>
  <a href="https://huggingface.co/docs/transformers"><img alt="Transformers" src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.40%2B-yellow"></a>
  <a href="https://huggingface.co/google/byt5-small"><img alt="Model: ByT5-small" src="https://img.shields.io/badge/model-ByT5--small-8A2BE2"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-informational"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code style: ruff" src="https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black"></a>
</p>

---

Most African-language text online is typed without the diacritics that carry its meaning:
`Sugbon sibesibe, Mama o gbagbo` instead of `Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́`. Every language
that has tackled this so far has done it with a one-off model. AfriNorm is one reusable
package: a byte-level ByT5 model, a shared evaluation harness, and a short recipe per language
(a YAML config, a data loader and a run script) — not a new codebase.

> **Status: research code, pre-release.** Trained on six languages with committed, reproducible
> results (below). There is **no published checkpoint yet** — to restore text today you train a
> model first (a few minutes to an hour on one GPU), then point the CLI at it. A `pip install
> afrinorm` release and HuggingFace checkpoints are planned; see [Roadmap](#roadmap).

## Results

Diacritic error rate (DER, lower is better) on the [AfriADR](https://huggingface.co/datasets/masakhane/AfriADR)
benchmark, mean ± std across 5 seeds (42 to 46), fine-tuned ByT5-small. Every seed ranks the
languages in the same order.

| Language | DER | CER | Diacritic F1 | Train size |
|---|---:|---:|---:|---:|
| Igbo (`ibo`) | 0.0602 ± 0.0030 | 0.0139 | 0.929 | 6,998 |
| Wolof (`wol`) | 0.0866 ± 0.0029 | 0.0084 | 0.917 | 3,360 |
| Yorùbá (`yor`) | 0.0946 ± 0.0014 | 0.0480 | 0.905 | 6,644 |
| Fon (`fon`) | 0.330 ± 0.003 | 0.0845 | 0.684 | 2,637 |
| Ghomálá' (`bbj`) | 0.387 ± 0.008 | 0.130 | 0.604 | 2,232 |

One joint model for all five languages had a lower DER than the five separate models on every
language (14 of 15 language-seed pairs, mean −5.1%, seeds 42 to 44). Its training code is still
on the `gpu-runs` branch and will be merged before release. ByT5-base lowered Yorùbá DER from
0.0946 to 0.0890 (three seeds) without changing the ranking.

A sixth language, Ewe, extended from [MAFAND-MT](https://github.com/masakhane-io/lafand-mt)
with no changes to the shared code: DER 1.0 → 0.645 ± 0.075 (three seeds, 10 epochs). Two more
candidates, Bambara and Twi,
did not extend — their MAFAND-MT text carries almost no diacritic marks (none in the Bambara
test set, one in the Twi test set), so there was nothing to learn or score; a real finding
about data availability, not a bug.

Every number above is a committed artifact: [`results/train_5seed.json`](results/train_5seed.json),
[`results/extra_runs_summary.json`](results/extra_runs_summary.json),
[`results/mafand_diacritic_coverage.json`](results/mafand_diacritic_coverage.json), with baselines and a
published-number calibration check in [`results/`](results/README.md). Why the languages rank
the way they do: [`COMPLEXITY_PROFILE.md`](COMPLEXITY_PROFILE.md).

## Install

Python 3.11+. Clone, then:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

That pulls a default PyTorch build. If you only want the evaluation harness and data tooling
(no training), a CPU-only build is smaller and enough:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

For training on a GPU, install the CUDA build of `torch` for your driver first, then
`pip install -e .`. The versions used for the reported results are pinned in
[`scripts/server_requirements_pin.txt`](scripts/server_requirements_pin.txt).

Check it works: `pytest` (no GPU or network needed).

To rebuild the paper's tables, figures and HTML reading copy from `results/`:

```bash
pip install -e ".[paper]"
python scripts/make_paper_tables.py
python scripts/make_paper_figures.py
python scripts/index_paper_figures.py
python scripts/render_paper_html.py
```

## Quickstart

### 1. Train a model

```python
from afrinorm.data.afriadr import load_split
from afrinorm.models.byt5 import TrainConfig, train_byt5

train = load_split("yor", "train")            # downloads AfriADR from HuggingFace on first use
val   = load_split("yor", "validation")

config = TrainConfig(lang="yor", output_dir="outputs", num_train_epochs=5,
                     metric_for_best_model="cer")   # pick checkpoints by real quality, not loss
model, tokenizer, checkpoint_dir = train_byt5(config, train, val)
```

Or from the command line: [`scripts/train_byt5.py`](scripts/train_byt5.py). Languages
available out of the box: `bbj`, `fon`, `ibo`, `wol`, `yor` (AfriADR) and `ewe`, `bam`, `twi`
(MAFAND-MT, via `afrinorm.data.mafand_mt`).

### 2. Restore text

```bash
afrinorm restore --lang yor input.txt --checkpoint outputs/yor/final
```

One input line in, one restored line out. Output is *skeleton-preserving* by construction: the
model can add, remove, or change diacritic marks, but can never alter a base letter you typed.

### 3. Score any model's output

The harness doesn't care where predictions came from — your model, a baseline, an LLM:

```python
from afrinorm.eval.metrics import evaluate_all

scores = evaluate_all(references, hypotheses)   # both: list[str], same order
# cer, wer, der, wder, bleu, chrf,
# diacritic_precision, diacritic_recall, diacritic_f1, skeleton_violation_rate
```

Read `der` alongside `skeleton_violation_rate`: when a hypothesis rewrites base letters, the
harness cannot cleanly separate a diacritic error from a base-letter one and DER is inflated
for that span. For AfriNorm's own output it never exceeds the data's own floor (zero for three AfriADR
languages, 1.8% for Wolof and 0.3% for Yorùbá, where some inputs already differ from their
references); for unconstrained models it is high.
Details in the module docstring of [`metrics.py`](src/afrinorm/eval/metrics.py).

## Add a language

A language needs a config file, a data loader and a run script. No new model code, and no
change to the shared training, decoding or scoring code.

1. Copy [`configs/languages/TEMPLATE.yaml`](configs/languages/TEMPLATE.yaml) to
   `configs/languages/<iso_code>.yaml` and fill in `language`, `iso_code`, `script`,
   `source_corpus`.
2. Derive `diacritic_inventory` from your data instead of guessing:
   ```python
   from afrinorm.eval.metrics import diacritic_marks_in_use
   marks = diacritic_marks_in_use([ex.target for ex in your_examples])
   ```
3. Provide a loader with the signature `load_split(lang, split) -> list[AfriADRExample]`
   returning (undiacritized `text`, diacritized `target`) pairs. If your corpus is already clean
   text, [`mafand_mt.py`](src/afrinorm/data/mafand_mt.py) shows how to strip diacritics to
   make the pairs.
4. **Check your corpus actually carries diacritics before you spend GPU time.** Bambara and Twi
   looked usable and weren't. One line catches this:
   ```python
   marked = sum(bool(diacritic_marks_in_use([ex.target])) for ex in your_examples) / len(your_examples)
   ```
   If most targets carry no mark at all, there is nothing for a model to learn from that corpus.
5. Validate: `load_language_config("configs/languages/<iso_code>.yaml")` raises a specific
   `LanguageConfigError` on anything malformed.
6. Write a run script that loads your splits and calls the shared training code.
   [`scripts/train_ext_server.py`](scripts/train_ext_server.py) does this for Ewe, Bambara and
   Twi. The run scripts do not read the config files yet; that is planned.

Sentences longer than 511 bytes are cut at that point in training and decoding, so check how many
of yours are that long ([`scripts/afriadr_length_audit.py`](scripts/afriadr_length_audit.py) shows
how).

Want it in the project? [CONTRIBUTING.md](CONTRIBUTING.md), or open a
[new-language issue](.github/ISSUE_TEMPLATE/new_language.md).

## Roadmap

- [x] Evaluation harness, validated against real data ([`VALIDATION.md`](VALIDATION.md))
- [x] ByT5 baseline on all 5 AfriADR languages, 5 seeds, CER-based checkpoint selection
- [x] Comparison baselines: BiLSTM-CRF, zero-shot Llama 3.3 70B, published-number calibration
- [x] Language extension: Ewe done (three seeds); Bambara/Twi blocked on data (see above)
- [x] Joint multilingual model (one model, all five AfriADR languages), three seeds; training
  code to be merged from the `gpu-runs` branch
- [x] Larger model check: ByT5-base on Yorùbá, three seeds
- [ ] Journal paper — drafted ([`PAPER_DRAFT.md`](PAPER_DRAFT.md)), under revision
- [ ] `pip install afrinorm`, HuggingFace checkpoints and model cards

## Documentation

| For… | Read |
|---|---|
| The full story: problem, method, literature, plan | [`docs/design.html`](docs/design.html) |
| A 10-minute overview to show colleagues | [`docs/PRESENTATION.md`](docs/PRESENTATION.md) |
| How the numbers were produced and what went wrong along the way | [`PHASE1_TRAINING_RESULTS.md`](PHASE1_TRAINING_RESULTS.md) |
| Which JSON backs which claim | [`results/README.md`](results/README.md) |
| The paper's figures: where each sits, what draws it, what it reads | [`paper_figures/README.md`](paper_figures/README.md) |
| Working on the code: layout, tests, GPU runs, branching | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) |
| What changed, in order | [`CHANGELOG.md`](CHANGELOG.md) |

## Attribution

**Data.** [masakhane/AfriADR](https://huggingface.co/datasets/masakhane/AfriADR) (Ojo et al.,
*AfroBench*), derived from [MAFAND-MT](https://github.com/masakhane-io/lafand-mt) (Adelani et
al.). Neither is redistributed here; loaders fetch from source at run time.

**Method.** [ByT5](https://huggingface.co/google/byt5-small) (Xue et al., 2022). AfriNorm
packages a proven byte-level approach as reusable infrastructure; it does not claim the
architecture. Skeleton-preserving inference follows Malik et al. (2026); complexity profiling
follows Cohen & Pinter (2026). Full citations in [`PAPER_DRAFT.md`](PAPER_DRAFT.md).

**Community.** [Masakhane](https://www.masakhane.io/) built AfriADR and models the
participatory approach this project follows. Language coverage added here is intended to be
contributed back, not kept separate.

## Citing

See [`CITATION.cff`](CITATION.cff). A paper citation will replace it once published.

## License

Apache-2.0 — see [LICENSE](LICENSE).
