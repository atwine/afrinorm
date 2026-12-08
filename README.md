<p align="center">
  <img src="docs/assets/logo.svg" alt="AfriNorm" width="120">
</p>

<h1 align="center">AfriNorm</h1>

<p align="center">
  Diacritic restoration for African languages: train a model, restore text, score any system.
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white"></a>
  <a href="https://huggingface.co/google/byt5-small"><img alt="Model: ByT5-small" src="https://img.shields.io/badge/model-ByT5--small-8A2BE2"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-informational"></a>
</p>

---

Most African-language text online is typed without its diacritics:
`Sugbon sibesibe, Mama o gbagbo` instead of `Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́`. AfriNorm puts
the marks back. It is one reusable package, not a one-off model per language: a byte-level
ByT5 model, a shared evaluation harness, and a short recipe for each new language.

Use it to:

- **Restore diacritics** in Yorùbá, Igbo, Wolof, Fon or Ghomálá' text.
- **Score any restoration system** (your model, a baseline, an LLM) on nine standard metrics
  plus a sanity check.
- **Add your own language** with a config file and a data loader, without writing model code.

> **Status: research code, pre-release.** There is no published model yet, so you train one
> first (minutes to an hour on one GPU). Pip and HuggingFace releases are planned.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/atwine/afrinorm.git
cd afrinorm
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                             # checks the install; no GPU or network needed
```

For GPU training, install the CUDA build of `torch` for your driver first. More install
options are in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#installing).

## Use it

### 1. Train a model

```bash
python scripts/train_byt5.py --lang yor --epochs 5
```

This downloads the [AfriADR](https://huggingface.co/datasets/masakhane/AfriADR) data on first
use, saves the model to `outputs/yor/final`, and prints its scores on the test set. Language
codes: `bbj`, `fon`, `ibo`, `wol`, `yor`.

### 2. Restore text

```bash
afrinorm restore --lang yor input.txt --checkpoint outputs/yor/final
```

One line in, one restored line out. The model only adds, removes or changes diacritic marks; it
never changes a base letter you typed.

### 3. Score any system's output

```python
from afrinorm.eval.metrics import evaluate_all

scores = evaluate_all(references, hypotheses)   # two lists of strings, same order
print(scores["der"])                            # diacritic error rate; lower is better
```

`scores` also holds CER, WER, word-level DER, BLEU, chrF, and diacritic precision, recall and
F1, plus `skeleton_violation_rate`: the share of sentences whose base letters differ from the
reference. Read DER alongside it, because DER is inflated where they differ. For AfriNorm's own
output it only reflects the data: zero for three languages, 1.8% for Wolof and 0.3% for
Yorùbá, where some inputs already differ from their references.

### 4. Add your language

A config file, a data loader and a run script; the shared code stays unchanged. Step by step,
including the one-line check that your corpus has diacritics to learn from:
[`docs/ADD_A_LANGUAGE.md`](docs/ADD_A_LANGUAGE.md).

## How well it works

Diacritic error rate (DER, lower is better) on the AfriADR test sets, ByT5-small, mean of 5 seeds.

| Language | DER |
|---|---:|
| Igbo (`ibo`) | 0.060 |
| Wolof (`wol`) | 0.087 |
| Yorùbá (`yor`) | 0.095 |
| Fon (`fon`) | 0.330 |
| Ghomálá' (`bbj`) | 0.387 |

Ewe, added with no change to the shared code, went from DER 1.0 to 0.645 ± 0.075 (three seeds;
the spread is wide). One joint model for all five languages has a lower DER than the separate
models on every language (three seeds); its training code is still on the `gpu-runs` branch
and will be merged before release. Per-language CER and diacritic F1:
[`paper_tables/table2_main.md`](paper_tables/table2_main.md). Every run and baseline:
[`results/README.md`](results/README.md). Why the languages rank this way:
[`COMPLEXITY_PROFILE.md`](COMPLEXITY_PROFILE.md). Status and roadmap:
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#status-and-roadmap).

## Learn more

| For | Read |
|---|---|
| The problem, method and literature | [`docs/design.html`](docs/design.html) |
| A 10-minute overview | [`docs/PRESENTATION.md`](docs/PRESENTATION.md) |
| Working on the code: layout, tests, GPU runs | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) |
| How the results were produced | [`PHASE1_TRAINING_RESULTS.md`](PHASE1_TRAINING_RESULTS.md) |
| Contributing | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| What changed | [`CHANGELOG.md`](CHANGELOG.md) |

## Credits

Data: [AfriADR](https://huggingface.co/datasets/masakhane/AfriADR) (Ojo et al., *AfroBench*),
built on [MAFAND-MT](https://github.com/masakhane-io/lafand-mt) (Adelani et al.). Neither is
redistributed here; the loaders fetch them at run time. Model:
[ByT5](https://huggingface.co/google/byt5-small) (Xue et al., 2022); AfriNorm packages this
proven approach as reusable tooling and does not claim the architecture. Skeleton-preserving
output follows Malik et al. (2026); complexity profiling follows Cohen & Pinter (2026).
Thanks to [Masakhane](https://www.masakhane.io/), whose participatory approach this project
follows; language coverage added here is meant to be contributed back. Full citations are in
[`PAPER_DRAFT.md`](PAPER_DRAFT.md).

## Cite and license

Cite with [`CITATION.cff`](CITATION.cff); a paper citation will replace it once published.
Licensed under [Apache-2.0](LICENSE).
