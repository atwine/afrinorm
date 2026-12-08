# Developing AfriNorm

Maintainer-facing notes: how the project is organised, how training actually gets run, and
the operational lessons learned along the way. If you just want to *use* AfriNorm, the
[README](../README.md) is enough; this file is for people changing it.

For how to file an issue or open a PR, see [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Repository layout

| Path | What it is |
|---|---|
| `src/afrinorm/data/` | Data loaders. The AfriADR and MAFAND-MT loaders expose `load_split(lang, split)` (the YAD loader is `load_split(split, diacritic_condition)`) and return aligned (undiacritized, diacritized) pairs. `afriadr.py` (the 5 benchmark languages), `mafand_mt.py` (Ewe/Bambara/Twi, strips diacritics itself), `yad.py` (Yorùbá calibration set), `config.py` (YAML loader/validator). |
| `src/afrinorm/models/byt5.py` | ByT5 fine-tuning (`TrainConfig`, `train_byt5`), inference (`generate_predictions`), skeleton-preserving projection (`project_to_skeleton`), CER/DER-based checkpoint selection (`build_compute_metrics`). |
| `src/afrinorm/eval/metrics.py` | The evaluation harness: CER, WER, DER, WDER, BLEU, ChrF, diacritic precision/recall/F1, plus the `skeleton_violation_rate` diagnostic. Standalone and importable. |
| `src/afrinorm/eval/complexity.py` | Cohen & Pinter diacritic-complexity metrics (RS, DTS, DSS, density). |
| `src/afrinorm/baselines/` | BiLSTM-CRF comparison baseline. Needs `pip install -e ".[baselines]"`. |
| `configs/languages/` | One YAML per language + `TEMPLATE.yaml`. |
| `scripts/` | Entry points. `train_3seed_server.py` / `train_ext_server.py` are the current training scripts (GPU server). `scripts/kaggle/` holds the older Kaggle-kernel versions, kept for reproducibility of past runs. |
| `results/` | Every reported number as committed JSON. See `results/README.md` for which file backs which claim. |
| `tests/` | `pytest`; 168 tests as of 2026-09-15, no GPU or network needed. |
| `handoff/` | Multi-agent coordination: `HANDOFF.md` (narrative log, read the top entry first), `TASKS.md` (task board), `PAPER_REVISION_PLAN.md` (paper issues list). |
| `docs/` | `design.html` (full design doc), `presentation.html`, `proposed-updates.html` (a historical project audit), this file. |

## Installing

The README covers the basic install. The other cases:

- **Evaluation harness and data tooling only, no training.** A CPU-only `torch` is smaller and
  enough:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -e ".[dev]"
  ```
- **Training on a GPU.** Install the CUDA build of `torch` for your driver first, then
  `pip install -e .`. The versions behind the reported results are pinned in
  [`scripts/server_requirements_pin.txt`](../scripts/server_requirements_pin.txt).

## Training from Python

Instead of `scripts/train_byt5.py`:

```python
from afrinorm.data.afriadr import load_split
from afrinorm.models.byt5 import TrainConfig, train_byt5

train = load_split("yor", "train")
val = load_split("yor", "validation")
config = TrainConfig(lang="yor", output_dir="outputs", num_train_epochs=5,
                     metric_for_best_model="cer")   # pick checkpoints by quality, not loss
model, tokenizer, checkpoint_dir = train_byt5(config, train, val)
```

`TrainConfig.metric_for_best_model` still defaults to `"loss"` so older scripts keep their
behaviour; the README's script and the published results use `"cer"`. Ewe, Bambara and Twi
load through `afrinorm.data.mafand_mt`.

## Rebuilding the paper's tables and figures

From `results/`, into `paper_tables/` and `paper_figures/` (what each figure shows and which
script draws it: [`paper_figures/README.md`](../paper_figures/README.md)):

```bash
pip install -e ".[paper]"
python scripts/make_paper_tables.py
python scripts/make_paper_figures.py
python scripts/index_paper_figures.py
python scripts/render_paper_html.py
```

## Status and roadmap

- [x] Evaluation harness, validated against real data ([`VALIDATION.md`](../VALIDATION.md))
- [x] ByT5 on all 5 AfriADR languages, 5 seeds, CER-based checkpoint selection
- [x] Comparison baselines: BiLSTM-CRF, zero-shot Llama 3.3 70B, published-number calibration
- [x] Language extension: Ewe done (three seeds); Bambara and Twi blocked on data (their
  MAFAND-MT text carries almost no diacritic marks)
- [x] Joint multilingual model, three seeds; training code to be merged from `gpu-runs`
- [x] Larger model check: ByT5-base on Yorùbá lowers DER from 0.0946 to 0.0890 (three seeds),
  same ranking
- [ ] Journal paper: drafted ([`PAPER_DRAFT.md`](../PAPER_DRAFT.md)), under review
- [ ] `pip install afrinorm`, HuggingFace checkpoints and model cards

## Running the tests

Always use the project venv's interpreter explicitly — the package is installed editable into
`.venv`, not system Python, and the collection errors from the wrong interpreter look like a
real breakage:

```bash
.venv/Scripts/python.exe -m pytest      # Windows
.venv/bin/python -m pytest              # macOS / Linux
```

`ruff check .` for lint (`line-length = 100`).

On Windows, set `PYTHONUTF8=1` for anything that prints or writes diacritics — the default
cp1252 console encoding otherwise crashes both this project's scripts and the `kaggle` CLI.

## Where training runs

**Current: a directly-accessible GPU server** (2x A100 80GB, no scheduler, no sudo). Scripts:
`scripts/train_3seed_server.py` (3-seed benchmark runs, resumable — skips seeds already in the
output JSON), `scripts/train_ext_server.py` (language-extension runs),
`scripts/check_server_progress.py` (status of a `nohup`'d run). Pin the environment with
`scripts/server_requirements_pin.txt` — a fresh `pip install -e .` floated to `torch==2.14` /
`transformers==5.17`, both of which had real bugs that cost a session to diagnose (see
`handoff/HANDOFF.md` entry 21). Access details (host, venv path, which GPU is ours) are in
that same entry, not here.

**Historical: Kaggle.** Phase 0/1 ran on Kaggle T4 kernels via `scripts/kaggle/`. Kept
because those scripts reproduce the numbers in `PHASE1_TRAINING_RESULTS.md`, and because
Kaggle is still the fallback if server access lapses. Notes that cost real time to learn:

- `kaggle.json` goes in `~/.kaggle/`, never in the repo. `pip install -e ".[kaggle]"`.
- `scripts/kaggle/push_code_dataset.py` packages `src/`, `configs/`, `pyproject.toml` as a
  private Kaggle Dataset so kernels get the code without a GitHub credential. Re-run after any
  code change. `scripts/kaggle/run_kernel.py <dir>` pushes, polls, pulls the log.
- **Pin `"machine_shape": "NvidiaTeslaT4"`** in every `kernel-metadata.json`. Kaggle's default
  can be a P100 whose compute capability (sm_60) the pre-installed PyTorch no longer supports:
  `torch.cuda.is_available()` returns `True` and every real op fails.
- **Never pull a checkpoint locally.** `kaggle kernels output` pulls all of `/kaggle/working`;
  pass `--output-file-pattern '\.(log|json|txt)$'` so only small artifacts come back.
- **Only three `machine_shape` values exist in the push API** (`NvidiaTeslaT4`,
  `NvidiaTeslaP100`, `Tpu1VmV38`) — the "T4 x2" option is UI-only. Confirmed in the SDK source
  and Kaggle/kaggle-api#821.
- `kaggle kernels logs -f` streams live output; `kernels output` returns nothing until done.
- **Every `scripts/kaggle/*/*.py` repeats the same ~6-line bootstrap block** (find the
  attached `afrinorm-code` dataset, `pip install` it). This is deliberate: a Kaggle
  `script`-type kernel uploads and runs exactly one `code_file` and cannot import a sibling
  `.py`. Centralising it would need a separate utility-script kernel wired into every kernel's
  `kernel_sources`. Any fix to that block must be hand-applied to all copies.
- **Never test against the live production kernel slug.** Kaggle has no dry-run; any push is
  a real run spending the shared 6 h/week quota. This mistake has been made and documented
  (HANDOFF entries 20-21).
- `requirements-kaggle.txt` pins the declared minimums, not a real `pip freeze` — see its
  header.

## Comparison baselines

- **BiLSTM-CRF** (`src/afrinorm/baselines/bilstm_crf.py`): CPU-trainable, ~60-70 min per
  language. Run with seeds 42 to 44 on all five AfriADR languages
  (`scripts/train_bilstm_crf_local.py`, `results/bilstm_crf_baseline_3seed.json`).
- **Zero-shot LLM** (`scripts/zeroshot_llm/zeroshot_llm.py`): any OpenAI-compatible endpoint
  via `--base-url`; `OPENROUTER_API_KEY` for OpenRouter; `--dry-run` estimates cost with no key.
  Per-sentence checkpointing so an interrupted run resumes without re-paying. The reported
  numbers used a self-hosted `Meta-Llama-3.3-70B-Instruct-AWQ-INT4` with server-default
  decoding — state that when quoting them.
- **Published-number reproduction** (`scripts/kaggle/reproduce_ayoola_yad/`): inference-only
  against `Davlan/mT5_base_yoruba_adr` on YAD's test file, ~90 min CPU.

## Branching and promotion

`main` (production, PR-only) ← `staging` ← `development` ← feature branches. New work branches
off `development`; nothing merges upward without a review pass, and nothing is pushed to
`origin` without the user's explicit go-ahead. Multi-agent task work uses git worktrees under
`../afrinorm-worktrees/` on `agent/<agent>/<task>` branches — see `handoff/AGENT_PROTOCOL.md`
and `handoff/TIER3_PROTOCOL.md`.

## Project history in one paragraph

Phase 0 built and validated the harness (`VALIDATION.md`). Phase 1 trained all 5 AfriADR
languages on Kaggle; the results were being capped by `no_repeat_ngram_size=3` applied at the
byte level, found by an independent project audit (`docs/proposed-updates.html`) and confirmed
by rescoring (`PHASE1_TRAINING_RESULTS.md`). Phase 1.5 added skeleton-preserving projection,
NFC normalisation at the data layer, diacritic precision/recall/F1, three comparison
baselines, and 3-seed reruns with CER-based checkpoint selection on the GPU server. In
October 2026 seeds 45 and 46 completed the current five-seed headline numbers
(`results/train_5seed.json`), alongside the joint model, ByT5-base and three Ewe seeds
(`results/extra_runs_summary.json`). Phase 2 extended the data pipeline to Ewe/Bambara/Twi from
MAFAND-MT; Ewe trained, Bambara/Twi turned out to carry almost no diacritic marks in that
corpus (none in the Bambara test split, one in the Twi test split; see
`results/mafand_diacritic_coverage.json`).
The paper (`PAPER_DRAFT.md`) is drafted and under revision for a journal
(`handoff/PAPER_REVISION_PLAN.md`). `CHANGELOG.md` has the detailed version.
