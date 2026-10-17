"""Prepare diacritic-restoration pairs from the MAFAND-MT translation corpus."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from urllib.request import urlretrieve

from afrinorm.data.afriadr import AfriADRExample, normalize_unicode
from afrinorm.eval.metrics import _to_letter_units

REPO_URL = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files"
LANGUAGE_PAIRS = {"twi": "en-twi", "bam": "fr-bam", "ewe": "fr-ewe"}
SPLITS = ("train", "dev", "test")


def strip_diacritics(text: str) -> str:
    """Remove combining marks while preserving each Unicode base character.

    Reusing the evaluation harness's letter-unit decomposition keeps whitespace
    and malformed leading-mark behavior consistent across data prep and scoring.
    Letters such as ``ɛ``, ``ɔ``, ``ɲ``, ``ŋ``, ``ɖ``, and ``ƒ`` are bases and
    therefore remain intact.
    """
    return unicodedata.normalize("NFC", "".join(unit.base for unit in _to_letter_units(text)))


def download_split(lang: str, split: str, cache_dir: str | Path | None = None) -> Path:
    """Download or reuse one official MAFAND-MT JSONL split."""
    _validate(lang, split)
    root = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "afrinorm"
    path = root / "mafand_mt" / LANGUAGE_PAIRS[lang] / f"{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Host and scheme are the fixed REPO_URL; lang and split pass _validate's allowlists.
        urlretrieve(f"{REPO_URL}/{LANGUAGE_PAIRS[lang]}/{split}.json", path)  # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
    return path


def load_jsonl(path: str | Path, target_key: str) -> list[AfriADRExample]:
    """Parse a MAFAND-MT JSONL file and synthesize restoration inputs."""
    examples: list[AfriADRExample] = []
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                target = json.loads(line)["translation"][target_key]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid MAFAND-MT record in {path}:{line_number}") from exc
            if not isinstance(target, str):
                raise TypeError(f"Invalid MAFAND-MT target in {path}:{line_number}")
            target = normalize_unicode(target)
            examples.append(AfriADRExample(text=strip_diacritics(target), target=target))
    return examples


def load_split(
    lang: str, split: str, *, data_dir: str | Path | None = None
) -> list[AfriADRExample]:
    """Load a real MAFAND-MT split for ``twi``, ``bam``, or ``ewe``."""
    _validate(lang, split)
    path = (
        Path(data_dir) / LANGUAGE_PAIRS[lang] / f"{split}.json"
        if data_dir is not None
        else download_split(lang, split)
    )
    return load_jsonl(path, lang)


def _validate(lang: str, split: str) -> None:
    if lang not in LANGUAGE_PAIRS:
        raise ValueError(f"Unknown MAFAND-MT language {lang!r}; must be one of {tuple(LANGUAGE_PAIRS)}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; must be one of {SPLITS}")
