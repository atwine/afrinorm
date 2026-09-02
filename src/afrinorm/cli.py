"""AfriNorm command-line interface.

Target shape (see docs/design.html, Section 4.5):

    afrinorm restore --lang yor input.txt
"""

import typer

app = typer.Typer(help="AfriNorm: African-language text normalization and diacritic restoration.")


@app.command()
def restore(
    input_path: str = typer.Argument(..., help="Path to a text file to restore diacritics for."),
    lang: str = typer.Option(..., "--lang", help="Language code, matching a config in configs/languages/."),
) -> None:
    """Restore diacritics for the given input file in the given language."""
    raise NotImplementedError(
        "Not yet implemented — this is a scaffolding placeholder. "
        "Model loading and inference land in Phase 1 of the build plan."
    )


if __name__ == "__main__":
    app()
