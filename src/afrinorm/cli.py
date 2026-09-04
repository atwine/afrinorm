"""AfriNorm command-line interface.

Target shape (see docs/design.html, Section 4.5):

    afrinorm restore --lang yor input.txt
"""

from pathlib import Path

import typer

from afrinorm.data.afriadr import LANGUAGES
from afrinorm.models.byt5 import DEFAULT_MODEL_NAME, generate_predictions, load_model_and_tokenizer

app = typer.Typer(help="AfriNorm: African-language text normalization and diacritic restoration.")
INPUT_PATH_ARGUMENT = typer.Argument(
    ..., exists=True, readable=True, help="UTF-8 text file to restore, one input per line."
)
LANG_OPTION = typer.Option(
    ..., "--lang", help="Language code, matching a config in configs/languages/."
)
CHECKPOINT_OPTION = typer.Option(
    None,
    "--checkpoint",
    help="Fine-tuned local checkpoint directory or Hugging Face model name; output is printed to stdout.",
)


@app.callback()
def main() -> None:
    """Run AfriNorm commands."""


@app.command()
def restore(
    input_path: Path = INPUT_PATH_ARGUMENT,
    lang: str = LANG_OPTION,
    checkpoint: str | None = CHECKPOINT_OPTION,
) -> None:
    """Restore each input line and print the corresponding output line to stdout."""
    if lang not in LANGUAGES:
        supported = ", ".join(LANGUAGES)
        raise typer.BadParameter(f"Unsupported language code {lang!r}; choose one of: {supported}.")

    model_name = checkpoint or DEFAULT_MODEL_NAME
    if checkpoint is None:
        typer.echo(
            "WARNING: no --checkpoint was supplied; using the un-fine-tuned "
            f"base model ({DEFAULT_MODEL_NAME}), whose restorations are not useful quality output.",
            err=True,
        )

    texts = input_path.read_text(encoding="utf-8").splitlines()
    model, tokenizer = load_model_and_tokenizer(model_name=model_name)
    predictions = generate_predictions(model, tokenizer, texts)
    for prediction in predictions:
        typer.echo(prediction)


if __name__ == "__main__":
    app()
