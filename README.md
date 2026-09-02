# AfriNorm

An open, language-agnostic toolkit for African-language text normalization and diacritic restoration.

> **Status:** scaffolding — no trained models or released package yet.

## What this is

Most African-language digital text is written without the diacritics — tone marks, underdots, accents — that
carry its meaning. Every language that has tackled this so far has done it with a one-off, bespoke model.
AfriNorm is a reusable, config-driven package: add a language via a YAML config and an aligned corpus, not a
new paper.

Full problem statement, methodology, literature grounding, and build plan: [`docs/design.html`](docs/design.html).

## Install

Not yet published. Once the package skeleton is functional:

```bash
uv sync
```

## Quickstart

```bash
afrinorm restore --lang yor input.txt
```

(Not yet implemented — this is the target CLI shape from the design doc.)

## License

Apache-2.0 — see [LICENSE](LICENSE).
