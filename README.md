# AfriNorm

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.40%2B-yellow)](https://huggingface.co/docs/transformers)
[![Model: ByT5](https://img.shields.io/badge/model-ByT5--small-8A2BE2)](https://huggingface.co/google/byt5-small)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-informational)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)

An open, language-agnostic toolkit for African-language text normalization and diacritic restoration.

> **Status:** Phase 0 complete (see [VALIDATION.md](VALIDATION.md)). Phase 1.5 (T9) complete —
> all 5 languages re-run with 3 seeds each and CER-based checkpoint selection, on a
> directly-accessible GPU server (2x A100) rather than Kaggle. **Final DER, mean ± std across
> seeds, best to worst: Igbo 0.0596 ± 0.0015, Wolof 0.0852 ± 0.0029, Yorùbá 0.0938 ± 0.0010,
> Fon 0.330 ± 0.004, Ghomálá' 0.389 ± 0.003.** Wolof and Yorùbá swapped positions relative to
> the earlier single-seed ranking — a genuine change under the corrected pipeline, not noise.
> T14 (Ewe training improvement, part of Phase 2's language extension) also complete: DER
> 1.0 → 0.634. Full numbers: [results/README.md](results/README.md),
> [results/train_3seed.json](results/train_3seed.json),
> [results/train_ext_t14.json](results/train_ext_t14.json). Narrative story (Phase 1's
> decisive decoding fix): [PHASE1_TRAINING_RESULTS.md](PHASE1_TRAINING_RESULTS.md). Full audit
> behind that investigation: [docs/proposed-updates.html](docs/proposed-updates.html) (scored
> 51/100 for publishability at the time); the corrected plan is in
> [docs/design.html](docs/design.html) Phase 1.5. Not a packaged release yet.

## What this is

Most African-language digital text is written without the diacritics — tone marks, underdots, accents — that
carry its meaning. Every language that has tackled this so far has done it with a one-off, bespoke model.
AfriNorm is a reusable, config-driven package: add a language via a YAML config and an aligned corpus, not a
new paper.

Full problem statement, methodology, literature grounding, and build plan: [`docs/design.html`](docs/design.html).

## Install

```bash
python -m venv .venv
# CPU-only torch is enough for the eval harness / data tooling — see VALIDATION.md
# and the handoff log for why, and for the CUDA build when training on GPU.
.venv/Scripts/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu  # Windows
.venv/Scripts/pip install -e ".[dev,api]"
```

(`uv sync` will work too once a `uv.lock` exists — not committed yet, plain `venv`+`pip` was used for Phase 0.)

## Quickstart

Run the eval harness against real data (5 AfriADR languages: Ghomálá', Fon, Igbo, Wolof, Yorùbá):

```bash
python scripts/inspect_afriadr.py
```

Run the tests:

```bash
pytest
```

The CLI shape this is building toward:

```bash
afrinorm restore --lang yor input.txt
```

(Not yet implemented — model training is Phase 1.)

## Plugging in

AfriNorm is built to be extended, not just used as-is. Three ways to plug in, depending on
what you're doing.

### Add a new language

No new code, no new model architecture — a language is a config file plus an aligned corpus
(undiacritized text ↔ its correctly diacritized form).

1. Copy [`configs/languages/TEMPLATE.yaml`](configs/languages/TEMPLATE.yaml) to
   `configs/languages/<iso_code>.yaml`.
2. Fill in `language`, `iso_code`, `script`, and `source_corpus` (one of `afriadr`,
   `mafand_mt`, `bloom_library`, `african_storybook`, `custom`).
3. Derive `diacritic_inventory` from real data rather than guessing — scan your corpus for
   the actual combining Unicode marks in use:
   ```python
   from afrinorm.eval.metrics import diacritic_marks_in_use
   marks = diacritic_marks_in_use([example.target for example in your_examples])
   ```
   (This is exactly how the 5 shipped configs were built — see `scripts/inspect_afriadr.py`.)
4. Validate it loads correctly:
   ```python
   from afrinorm.data.config import load_language_config
   config = load_language_config("configs/languages/<iso_code>.yaml")
   ```
   A malformed field (wrong type, unknown value) raises `LanguageConfigError` with a specific
   message — it won't silently load something broken.

### Score your own model's output

The eval harness doesn't care where the predictions came from — bring your own model,
your own baseline, or a competitor's results, and score them the same way this project does:

```python
from afrinorm.eval.metrics import evaluate_all

references = [...]   # correctly diacritized text
hypotheses = [...]   # your model's predictions, same order
scores = evaluate_all(references, hypotheses)
# {'cer': ..., 'wer': ..., 'der': ..., 'wder': ..., 'bleu': ..., 'chrf': ..., 'skeleton_violation_rate': ...}
```

`skeleton_violation_rate` is a diagnostic, not a metric to optimize — see the module
docstring in [`src/afrinorm/eval/metrics.py`](src/afrinorm/eval/metrics.py) for what it means
and its known limitation.

### Train ByT5 on a new language or corpus

```python
from afrinorm.data.afriadr import load_split
from afrinorm.models.byt5 import TrainConfig, train_byt5, generate_predictions

train_examples = load_split("yor", "train")       # or your own AfriADRExample list
val_examples = load_split("yor", "validation")

config = TrainConfig(lang="yor", output_dir="outputs")
model, tokenizer, checkpoint_dir = train_byt5(config, train_examples, val_examples)
```

See [`scripts/train_byt5.py`](scripts/train_byt5.py) for the full CLI version, and the
[GPU (Kaggle)](#gpu-kaggle) section below for running this on a real GPU rather than a laptop.

Have a change that should live in the project itself rather than your own script? See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Status / roadmap

Phases match [`docs/design.html`](docs/design.html) Section 7.

- [x] **Phase 0 — Scoping & harness.** Eval harness (CER/WER/DER/WDER/BLEU/ChrF) built
      and validated against real AfriADR data across all 5 languages. See
      [VALIDATION.md](VALIDATION.md).
- [x] **Phase 1 — Baseline on AfriADR.** Full-dataset training complete, all 5 languages. The
      results were being suppressed by a decoding default (`no_repeat_ngram_size=3` applied at
      the byte level) — root-caused via a project audit, then confirmed by directly
      rescoring/retraining with it removed. See
      [PHASE1_TRAINING_RESULTS.md](PHASE1_TRAINING_RESULTS.md) for that investigation's full
      story (superseded as the headline numbers by Phase 1.5 below). Comparison baselines
      (BiLSTM-CRF for `ibo`/`yor`, zero-shot LLM for all 5, a published-number reproduction
      check) and a complexity-profiling pass (Cohen & Pinter's framework, applied
      retrospectively rather than as a pre-registered prediction — tracked in
      [issue #12](https://github.com/atwine/afrinorm/issues/12)) are also done — see
      `results/README.md` and [COMPLEXITY_PROFILE.md](COMPLEXITY_PROFILE.md). These are
      automatic-metric numbers against a synthetic benchmark (diacritics mechanically stripped
      from clean text); a hand-check against real user text hasn't been done yet — see the
      "Caveat" subsection of PHASE1_TRAINING_RESULTS.md's "What this means going forward".
- [x] **Phase 1.5 — 3-seed reruns, real checkpoint selection (T9).** All 5 languages
      re-trained 3 times each with different seeds, selecting each seed's best checkpoint by
      real CER rather than validation loss. Run directly on a GPU server (2x A100) rather than
      Kaggle, after Kaggle's weekly GPU quota repeatedly blocked it. **This is the current
      headline result** — see the Status line at the top of this file, and
      [results/README.md](results/README.md) for the full numbers plus the 4 real bugs found
      and fixed to get a trustworthy result at this scale.
- [ ] **Phase 2 — Extend coverage** beyond AfriADR's 5 languages. Data pipeline built for Ewe,
      Bambara, Twi (sourced from MAFAND-MT); `ewe` trained and improved (DER 1.0 → 0.634, T14).
      Bambara/Twi blocked: MAFAND-MT's real text for those two is 86%/99.9% already-
      undiacritized in practice (a data-source limitation, not a pipeline bug) — a real,
      well-diacritized Bambara source (Bamádába) was found but is on hold pending a licensing
      question; Twi still has no usable source found at all.
- [ ] **Phase 3 — Package & release** (pip package, HF model/dataset cards, demo).
- [ ] **Phase 4 — Write-up & submission** (arXiv preprint, AfricaNLP workshop).

## GPU (Kaggle)

Training runs on Kaggle rather than requiring the team's A100s to be reconfigured. Setup:

1. Download `kaggle.json` from [kaggle.com/settings/api](https://www.kaggle.com/settings/api)
   and place it at `~/.kaggle/kaggle.json` — **never inside this repo.**
2. `pip install -e ".[kaggle]"`
3. `python scripts/kaggle/push_code_dataset.py` — packages `src/`, `configs/`, and
   `pyproject.toml` as a private Kaggle Dataset (`<you>/afrinorm-code`). Re-run any time
   the code changes.
4. `python scripts/kaggle/run_kernel.py scripts/kaggle/smoke_test` — pushes a kernel,
   polls until it finishes, pulls the log back. The smoke test proves the whole pipeline
   (dataset attaches → package installs → GPU actually runs a real op, not just
   `is_available()` → the eval harness and configs work) before any training code exists.
   Verified working end-to-end on a real Tesla T4.
5. On Windows, run with `PYTHONUTF8=1` set — the `kaggle` CLI's own file-writing hits the
   same cp1252 console-encoding issue as `scripts/inspect_afriadr.py` otherwise.

To reproduce a past run against a known environment instead of whatever PyPI
serves on the day, [`requirements-kaggle.txt`](requirements-kaggle.txt) pins the
same dependency set as `pyproject.toml`'s `dependencies` + `kaggle` extra to
exact versions. (Caveat: those pins are the declared minimums, not versions
captured from a real Kaggle `pip freeze` — see the file's header comment.)

**Kernels default to whatever GPU Kaggle assigns**, which can be a Tesla P100 —
found the hard way that Kaggle's current default image ships a PyTorch build that no
longer supports the P100's compute capability (sm_60), so `torch.cuda.is_available()`
returns `True` while every real op fails. Pin `"machine_shape": "NvidiaTeslaT4"` in
`kernel-metadata.json` (as the smoke test does) rather than leaving it to chance.

**A training kernel's checkpoint should stay on Kaggle, not get pulled locally.**
`kaggle kernels output` pulls everything under `/kaggle/working` by default — for a
training run that means a multi-GB model checkpoint over whatever connection is running
`run_kernel.py` (this happened once, broke mid-download, wasted real time). Pass
`--output-file-pattern '\.(log|json|txt)$'` to pull only small text/log/results
artifacts; the checkpoint stays retained on Kaggle, browsable/downloadable from the
kernel's own page whenever it's actually needed. See `scripts/kaggle/train_smoke/` for
the pattern a real training kernel should follow.

**Every `scripts/kaggle/*/*.py` entry script repeats the same ~6-line "find the
attached `afrinorm-code` dataset, `pip install` it" block, deliberately, not by
oversight** (code review finding, `staging..development`). A Kaggle `script`-type
kernel only uploads and runs its one `code_file` — it cannot `import` a sibling
`.py` file from the same local directory the way a normal package can, so this
bootstrap logic can't be centralized into a shared module without either
publishing it as its own separate utility-script kernel and wiring every kernel's
`kernel_sources` to it (real extra infrastructure, not attempted here), or
templating each script at push time. Given the constraint, the priority was
making the duplication *correct* rather than eliminating it: it's now covered by
the fact that `p.parent.name != "src"` detail exists identically in all 9 copies,
and any future fix to this block needs to be hand-applied to all of them.

## Comparison baselines (`scripts/kaggle/bilstm_crf_baseline/`, `scripts/zeroshot_llm/`)

Phase 1.5 added two comparison baselines against the fine-tuned ByT5 model (see
`PHASE1_TRAINING_RESULTS.md`'s "Comparison baselines" section for the real numbers):

- **BiLSTM-CRF** needs the optional `baselines` extra: `pip install -e ".[baselines]"`
  (adds `pytorch-crf`). Small enough to train locally on CPU — no Kaggle needed.
- **Zero-shot LLM baseline** (`scripts/zeroshot_llm/zeroshot_llm.py`) calls an
  OpenAI-compatible chat-completions endpoint. Set `OPENROUTER_API_KEY` in the
  environment (or a local `.env` file, already gitignored) before a real run — `--dry-run`
  estimates cost first and needs no key. `--base-url` can point it at any
  OpenAI-compatible endpoint instead of OpenRouter, including a self-hosted server, at
  zero API cost.

## More

- [`docs/PRESENTATION.md`](docs/PRESENTATION.md) / [`docs/presentation.html`](docs/presentation.html)
  — the short version: what this is, why it matters, what we built, in plain language.
  Built for presenting to colleagues, not just reading.
- [`docs/design.html`](docs/design.html) — full problem statement, methodology, literature
  grounding, dataset survey, and the phased build plan.
- [VALIDATION.md](VALIDATION.md) — how the eval harness was validated, and the real numbers.
- [PHASE1_SMOKE_TEST.md](PHASE1_SMOKE_TEST.md) — the Phase 1 training pipeline, verified
  end-to-end on a real GPU, including two real bugs found and fixed in the process.
- [PHASE1_TRAINING_RESULTS.md](PHASE1_TRAINING_RESULTS.md) — the real full-dataset results,
  all 5 languages, including a corrected hypothesis and a finding that connects a recurring
  artifact to the metric numbers themselves.
- [`results/`](results/) — the same per-run numbers as machine-readable JSON (one file per
  training/rescoring run), so the headline results are reproducible from the repo rather than
  only from Kaggle kernel pages. See [`results/README.md`](results/README.md).
- [COMPLEXITY_PROFILE.md](COMPLEXITY_PROFILE.md) — why Igbo is the strongest language and
  Ghomálá' the weakest, using a published diacritic-complexity framework rather than guessing.
- [CHANGELOG.md](CHANGELOG.md) — what's shipped, in order.
- [CONTRIBUTING.md](CONTRIBUTING.md) — how to file an issue, open a PR, and what gets checked
  before either gets reviewed.
- [`handoff/HANDOFF.md`](handoff/HANDOFF.md) — running status log for switching between
  agents (Claude / Devin) working on this repo; read this first if you're picking up
  where someone else left off.

## Branching

`main` (production, PR-only) ← `staging` ← `development` ← feature branches. New work
always branches off `development`; nothing merges upward without review.

## Attribution

AfriNorm builds directly on prior open work rather than starting from zero, and that
work deserves to be named, not just linked from a sources list buried in a design doc.

**Data.** All 5 languages' data comes from
[masakhane/AfriADR](https://huggingface.co/datasets/masakhane/AfriADR) (Ojo et al.,
*AfroBench*), itself derived from
[masakhane-io/lafand-mt](https://github.com/masakhane-io/lafand-mt) (MAFAND-MT). Neither
dataset is redistributed here — `src/afrinorm/data/afriadr.py` pulls them directly from
their own source at run time.

**Method.** The core architecture is [ByT5](https://huggingface.co/google/byt5-small)
(Xue et al., 2022) — a byte-level sequence-to-sequence model. AfriNorm didn't invent this
architecture; it packages a proven technique as reusable, config-driven infrastructure for
African-language diacritic restoration specifically, extending the same approach
independently converged on by recent single-language work (see
[`docs/design.html`](docs/design.html) Section 2 for the specific papers).

**Community.** [Masakhane](https://www.masakhane.io/) built and released AfriADR as part of
AfroBench, and their participatory research methodology is the model this project follows
for engaging the wider African-NLP community rather than working in isolation. Where
AfriNorm extends language coverage beyond AfriADR's original 5, that work is intended to be
contributed back, not kept separate — see [`docs/design.html`](docs/design.html) Section 6.

**Software citation.** See [`CITATION.cff`](CITATION.cff) if you're citing this repository
directly. A paper citation will be added here once one exists (see the
[Status / roadmap](#status--roadmap) Phase 4).

## License

Apache-2.0 — see [LICENSE](LICENSE).
