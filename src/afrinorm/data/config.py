"""Per-language config loading and validation.

Schema matches docs/design.html, Section 4.2, and configs/languages/TEMPLATE.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

VALID_SOURCE_CORPORA = {"afriadr", "mafand_mt", "bloom_library", "african_storybook", "custom"}
VALID_EVAL_METRICS = {
    "cer", "wer", "der", "wder", "bleu", "chrf",
    "diacritic_precision", "diacritic_recall", "diacritic_f1",
}


class LanguageConfigError(ValueError):
    """Raised when a language config file is malformed or fails validation."""


@dataclass(frozen=True)
class LanguageConfig:
    language: str
    iso_code: str
    script: str
    diacritic_inventory: tuple[str, ...]
    source_corpus: str
    skeleton_preserving: bool
    eval_metrics: tuple[str, ...] = field(default_factory=tuple)

    @staticmethod
    def from_dict(data: dict, *, source_path: str | None = None) -> LanguageConfig:
        where = f" ({source_path})" if source_path else ""
        required = ["language", "iso_code", "script", "source_corpus", "skeleton_preserving"]
        missing = [k for k in required if k not in data]
        if missing:
            raise LanguageConfigError(f"Missing required field(s) {missing}{where}")

        source_corpus = data["source_corpus"]
        if source_corpus not in VALID_SOURCE_CORPORA:
            raise LanguageConfigError(
                f"Invalid source_corpus {source_corpus!r}{where}; "
                f"must be one of {sorted(VALID_SOURCE_CORPORA)}"
            )

        raw_eval_metrics = data.get("eval_metrics", [])
        if not isinstance(raw_eval_metrics, list):
            raise LanguageConfigError(
                f"eval_metrics must be a list, got {type(raw_eval_metrics).__name__}{where} "
                f"(a bare string like 'cer' silently splits into per-character entries "
                f"if not caught here — did you mean [{raw_eval_metrics!r}]?)"
            )
        eval_metrics = tuple(raw_eval_metrics)
        unknown_metrics = set(eval_metrics) - VALID_EVAL_METRICS
        if unknown_metrics:
            raise LanguageConfigError(
                f"Unknown eval_metrics {sorted(unknown_metrics)}{where}; "
                f"must be a subset of {sorted(VALID_EVAL_METRICS)}"
            )

        raw_diacritic_inventory = data.get("diacritic_inventory", [])
        if not isinstance(raw_diacritic_inventory, list):
            raise LanguageConfigError(
                f"diacritic_inventory must be a list, got "
                f"{type(raw_diacritic_inventory).__name__}{where} (a bare string silently "
                f"splits into individual characters if not caught here — did you mean "
                f"[{raw_diacritic_inventory!r}]?)"
            )

        if not isinstance(data["skeleton_preserving"], bool):
            raise LanguageConfigError(f"skeleton_preserving must be a boolean{where}")

        return LanguageConfig(
            language=data["language"],
            iso_code=data["iso_code"],
            script=data["script"],
            diacritic_inventory=tuple(raw_diacritic_inventory),
            source_corpus=source_corpus,
            skeleton_preserving=data["skeleton_preserving"],
            eval_metrics=eval_metrics,
        )


def load_language_config(path: str | Path) -> LanguageConfig:
    """Load and validate a single language YAML config file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise LanguageConfigError(f"Config file did not parse to a mapping: {path}")
    return LanguageConfig.from_dict(data, source_path=str(path))


def load_all_language_configs(configs_dir: str | Path) -> dict[str, LanguageConfig]:
    """Load every *.yaml file in a directory (except TEMPLATE.yaml), keyed by iso_code."""
    configs_dir = Path(configs_dir)
    configs: dict[str, LanguageConfig] = {}
    for yaml_path in sorted(configs_dir.glob("*.yaml")):
        if yaml_path.stem.upper() == "TEMPLATE":
            continue
        cfg = load_language_config(yaml_path)
        if cfg.iso_code in configs:
            raise LanguageConfigError(
                f"Duplicate iso_code {cfg.iso_code!r}: {yaml_path} and an earlier config"
            )
        configs[cfg.iso_code] = cfg
    return configs
