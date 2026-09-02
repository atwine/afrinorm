# AfriNorm

An open, language-agnostic toolkit for African-language text normalization and diacritic restoration.

> **Status:** Phase 0 complete (see [VALIDATION.md](VALIDATION.md)). Phase 1 training
> pipeline built and verified end-to-end on a real GPU with real pretrained weights (see
> [PHASE1_SMOKE_TEST.md](PHASE1_SMOKE_TEST.md)) — the full-scale training run hasn't happened
> yet. `afrinorm restore` is still a stub.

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

## Status / roadmap

Phases match [`docs/design.html`](docs/design.html) Section 7.

- [x] **Phase 0 — Scoping & harness.** Eval harness (CER/WER/DER/WDER/BLEU/ChrF) built
      and validated against real AfriADR data across all 5 languages. See
      [VALIDATION.md](VALIDATION.md).
- [ ] **Phase 1 — Baseline on AfriADR.** Training pipeline (`src/afrinorm/models/byt5.py`,
      `scripts/train_byt5.py`) built and verified end-to-end on a real T4 with real
      pretrained weights — see [PHASE1_SMOKE_TEST.md](PHASE1_SMOKE_TEST.md). Still to do:
      the real full-dataset run per language, the comparison baselines, and the
      complexity-profiling pass.
- [ ] **Phase 2 — Extend coverage** beyond AfriADR's 5 languages.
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

## More

- [`docs/design.html`](docs/design.html) — full problem statement, methodology, literature
  grounding, dataset survey, and the phased build plan.
- [VALIDATION.md](VALIDATION.md) — how the eval harness was validated, and the real numbers.
- [PHASE1_SMOKE_TEST.md](PHASE1_SMOKE_TEST.md) — the Phase 1 training pipeline, verified
  end-to-end on a real GPU, including two real bugs found and fixed in the process.
- [CHANGELOG.md](CHANGELOG.md) — what's shipped, in order.
- [`handoff/HANDOFF.md`](handoff/HANDOFF.md) — running status log for switching between
  agents (Claude / Devin) working on this repo; read this first if you're picking up
  where someone else left off.

## Branching

`main` (production, PR-only) ← `staging` ← `development` ← feature branches. New work
always branches off `development`; nothing merges upward without review.

## License

Apache-2.0 — see [LICENSE](LICENSE).
