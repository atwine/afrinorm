# T5 — Implement the `afrinorm restore` CLI command

**Difficulty:** medium. **Needs GPU/Kaggle/API:** no for implementation and unit tests (mock
the model, same pattern `tests/test_byt5.py` already uses with a tiny randomly-initialized
model). A real end-to-end manual run against a real trained checkpoint isn't possible on this
machine right now — see the note at the bottom — and is explicitly out of scope for this task.
**Files touched:** `src/afrinorm/cli.py`, plus a new test file.

## Background

`src/afrinorm/cli.py` is a stub — the entire `restore` command just raises
`NotImplementedError`. The target shape, from the file's own docstring:

```
afrinorm restore --lang yor input.txt
```

## What to do

1. Implement the `restore` command in `src/afrinorm/cli.py` using the library functions that
   already exist and are already tested:
   - `afrinorm.models.byt5.load_model_and_tokenizer(model_name=...)` — note `model_name` is
     passed straight to HuggingFace's `from_pretrained`, which accepts either a Hub model
     name or a local directory path. Add a CLI option (e.g. `--checkpoint`) letting the user
     point at a local checkpoint directory instead of the bare pretrained `google/byt5-small`
     weights — restoring diacritics with the un-fine-tuned base model isn't useful, but the
     command should still run without crashing if no checkpoint is given (print a clear
     warning that it's using the un-fine-tuned base model, don't just silently produce
     nonsense output).
   - `afrinorm.models.byt5.generate_predictions(model, tokenizer, texts, ...)` for the actual
     restoration.
2. Read `input_path`, split it into lines (or however the file is naturally structured — check
   `afrinorm.data.afriadr`'s example format for a sane default), run restoration on each line,
   and write the result — either print to stdout or write to a sibling output file; pick one
   and document it clearly in the command's `--help` text (`typer` gives you this for free
   from docstrings/argument help strings, matching the existing style in this file).
3. Validate `--lang` against `afrinorm.data.afriadr.LANGUAGES` (or the configs in
   `configs/languages/`) and give a clear, specific error for an unsupported language code
   rather than a raw stack trace.

## Tests

New file `tests/test_cli.py`, following the mocking pattern already established in
`tests/test_byt5.py` (a tiny randomly-initialized ByT5 model + `monkeypatch`, not a real
trained checkpoint, not a real Kaggle-downloaded model):

- `restore` with a valid `--lang` runs end-to-end against a tiny mock model without crashing
  and produces output for every input line.
- `restore` with an invalid `--lang` fails with a clear, specific message (not a raw
  traceback).
- `restore` without `--checkpoint` warns clearly that it's using the un-fine-tuned base model,
  rather than silently proceeding.
- Use `typer.testing.CliRunner` (typer's own test helper) to invoke the command in tests
  rather than calling `main()`/`app()` directly, if that fits this project's existing test
  conventions better — check how `pyproject.toml`'s `dev` extra dependencies are set up
  first, since `typer`'s test runner may need `typer[all]` or a separate test extra.

## Done means

- `afrinorm restore --lang yor some_file.txt` runs without crashing (against a real or mock
  model) and produces restored output.
- New tests pass, and the full existing suite (`pytest`) still passes.
- `ruff check .` is clean.
- **Note this limitation explicitly in your status report, don't just leave it unsaid**: this
  task cannot be manually end-to-end verified against a real trained checkpoint on this
  machine, because per this project's own convention (see `README.md`'s "GPU (Kaggle)"
  section) trained checkpoints stay on Kaggle and are never pulled locally. If you want real
  manual verification, that requires deliberately downloading one checkpoint once — flag it
  as a follow-up, don't do it silently as part of this task.
