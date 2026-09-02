# AfriNorm

An open, language-agnostic toolkit for African-language text normalization and diacritic restoration.

> **Status:** Phase 0 — eval harness built and validated against real data (see
> [VALIDATION.md](VALIDATION.md)). No trained model yet; `afrinorm restore` is still a stub.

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
- [ ] **Phase 1 — Baseline on AfriADR.** Fine-tune ByT5-small per language, train the
      comparison baselines, run the complexity-profiling pass. Needs real GPU memory —
      done on the A100 machine, not this repo's dev laptop.
- [ ] **Phase 2 — Extend coverage** beyond AfriADR's 5 languages.
- [ ] **Phase 3 — Package & release** (pip package, HF model/dataset cards, demo).
- [ ] **Phase 4 — Write-up & submission** (arXiv preprint, AfricaNLP workshop).

## More

- [`docs/design.html`](docs/design.html) — full problem statement, methodology, literature
  grounding, dataset survey, and the phased build plan.
- [VALIDATION.md](VALIDATION.md) — how the eval harness was validated, and the real numbers.
- [CHANGELOG.md](CHANGELOG.md) — what's shipped, in order.
- [`handoff/HANDOFF.md`](handoff/HANDOFF.md) — running status log for switching between
  agents (Claude / Devin) working on this repo; read this first if you're picking up
  where someone else left off.

## Branching

`main` (production, PR-only) ← `staging` ← `development` ← feature branches. New work
always branches off `development`; nothing merges upward without review.

## License

Apache-2.0 — see [LICENSE](LICENSE).
