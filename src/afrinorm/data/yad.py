"""Loader for YAD (Yorùbá Automatic Diacritization Dataset), from its real
GitHub release: https://github.com/ajesujoba/YAD (Olawole, Alabi, Sakpere &
Adelani, "YAD: Leveraging T5 for improved automatic diacritization of Yorùbá
text", AfricaNLP @ ICLR 2024, arXiv:2412.20218).

**Important -- this is NOT the same repository as Niger-Volta-LTI/yoruba-adr.**
That is a separate, older (2018) project (Iroro Orife's seq2seq-attention
diacritic restorer) -- it is the source of the "2018 Volta Baseline" that
Ayoola & Olukanmi (2026) also evaluate, but it is not where the YAD *dataset*
or its test split live. `docs/design.html`'s dataset table conflates the two
as if they were the same source; confirmed directly by inspecting both GitHub
repositories (this repo has the `data/json/{train,dev,test}` structure
described below; Niger-Volta-LTI/yoruba-adr is a training codebase with no
such released, versioned benchmark split).

Confirmed by direct inspection of the real repo (raw file fetches + the GitHub
Contents API, not assumed from either paper's prose):

- Format: JSON Lines (one JSON object per line, not a single JSON array).
  Each line: `{"translation": {"unyo": "<undiacritized>", "dcyo": "<diacritized>"}}`.
  ("unyo" = undiacritized Yorùbá, "dcyo" = diacritized-correct Yorùbá --
  inferred from content, not documented in the repo's own near-empty READMEs.)
- `data/json/dev/dev.json`: 3,326 lines -- matches the YAD paper's Table 2
  "Dev: 3,326" for the YAD corpus exactly. No diacritic-removal-condition
  subfolders; this file's own "unyo" field is whatever stripping the release
  used for the dev split.
- `data/json/test/no_diac/yad_test.json` (NOT `yad2_test.json`) is the file
  this loader actually uses for `diacritic_condition="no_diac"`, confirmed
  directly against the paper's own text (accessed via a proxy after MDPI's
  direct-fetch block, see the task brief/TASKS.md T8c-devin row for how):
  "This study uses yad_test.json exclusively in comparing all systems -- the
  complete diacritic removal file without perturbations." `yad2_test.json`
  is a DIFFERENT file that "applies all four perturbation heuristics,
  including word deletion and word-order swapping" -- an earlier version of
  this loader used `yad2_test.json` by mistake (reasoning from the repo's
  own top-level `test.json` file being byte-identical to `yad2_test.json`,
  which is real but turned out to be the wrong signal -- the paper doesn't
  use the top-level combined file at all). Both files have 3,330 lines
  (matching the paper's reported test-set size), which is exactly why this
  was easy to get wrong without checking the paper's text directly: file
  size alone doesn't distinguish them.
- `data/json/test/` provides two explicit stripping conditions as
  subfolders, each with the same sub-corpora (bible/greetings/gv/ntrex) plus
  the yad/yad2 pair described above:
    - `no_diac/`: ALL diacritics removed (both tone accents and underdots) --
      e.g. "Ẹ" (underdot) collapses to plain "E". This is the "complete
      diacritic removal condition" Ayoola & Olukanmi (2026) explicitly say
      they evaluated on.
    - `no_accent/`: only tone accents removed, underdots (a base-letter
      orthographic distinction in Yorùbá, e.g. ẹ/ọ/ṣ, not a tone mark) are
      kept -- a partial-removal condition, not the one this project's T8c
      calibration check targets, but supported here for completeness/future
      use.
- `data/json/train/` has NO diacritic-condition subfolders and is split
  across multiple sub-corpora, some zip-compressed
  (`jw300_train.json.zip`, `mix_train.json.zip`, `mix_gt_train.json.zip`) and
  some not (`bible_train.json`, `greetings_train.json`, `menyo_train.json`).
  **This loader deliberately does not support "train"** -- see `load_split`'s
  docstring for why that's a real, intentional scope decision, not an
  oversight.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass

import requests

REPO_RAW_BASE = "https://raw.githubusercontent.com/ajesujoba/YAD/main"
SPLITS = ("dev", "test")
DIACRITIC_CONDITIONS = ("no_diac", "no_accent")
# The canonical combined test file for each split, relative to REPO_RAW_BASE.
# "test" additionally supports both diacritic-removal conditions (see
# DIACRITIC_CONDITIONS); "dev" has only one released version.
_TEST_PATHS = {
    "no_diac": "data/json/test/no_diac/yad_test.json",
    "no_accent": "data/json/test/no_accent/yad_test.json",
}
_DEV_PATH = "data/json/dev/dev.json"


@dataclass(frozen=True)
class YADExample:
    text: str  # undiacritized source ("unyo" in the raw JSON)
    target: str  # fully diacritized reference ("dcyo" in the raw JSON)


def normalize_unicode(text: str) -> str:
    """Canonicalize to NFC, same rationale and convention as
    `afrinorm.data.afriadr.normalize_unicode`: keeps byte/character sequences
    consistent regardless of which Unicode normalization form the raw GitHub
    JSON happened to use for a given line, and matches the NFC form
    `afrinorm.eval.metrics` and the rest of this project's data pipeline
    already assume for reference text. Not implemented by importing
    afriadr's copy -- these are two independent per-dataset loader modules
    by this project's own convention, not meant to share a private helper.
    """
    return unicodedata.normalize("NFC", text)


def parse_jsonl_translation_pairs(raw_text: str) -> list[YADExample]:
    """Parse YAD's JSON-Lines format into (text, target) pairs.

    Pure function, no network -- kept separate from `download_split` so it's
    testable against a hand-written fixture matching the real format
    (confirmed directly against the live repo; see the module docstring)
    without needing a real download in a test run. Blank lines are skipped
    (defensive against a possible trailing newline; not observed to be
    load-bearing in the real files, but cheap to guard against).
    """
    examples = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        translation = row["translation"]
        examples.append(
            YADExample(
                text=normalize_unicode(translation["unyo"]),
                target=normalize_unicode(translation["dcyo"]),
            )
        )
    return examples


def download_split(split: str, diacritic_condition: str = "no_diac", timeout: float = 30.0) -> str:
    """Fetch one split's raw JSON-Lines text directly from GitHub's raw
    content host. Unlike `afrinorm.data.afriadr.download_split` (HuggingFace
    Hub, with `hf_hub_download`'s own on-disk caching), this is a plain
    `requests.get` with no caching layer: YAD's files are small (~1 MB at
    most for the combined test file) and this loader is meant to be called
    once per Kaggle kernel run, so HF Hub's more elaborate cache machinery
    would be unused complexity here, not a real win.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown YAD split {split!r}; must be one of {SPLITS}")
    if split == "dev":
        path = _DEV_PATH
    else:
        if diacritic_condition not in DIACRITIC_CONDITIONS:
            raise ValueError(
                f"Unknown diacritic_condition {diacritic_condition!r}; "
                f"must be one of {DIACRITIC_CONDITIONS}"
            )
        path = _TEST_PATHS[diacritic_condition]
    url = f"{REPO_RAW_BASE}/{path}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text


def load_split(split: str, diacritic_condition: str = "no_diac") -> list[YADExample]:
    """Load one YAD split as a list of (text, target) examples, NFC-normalized.

    `diacritic_condition` only affects `split="test"` (`"dev"` has a single
    released version with no condition breakdown) and defaults to
    `"no_diac"` -- the "complete diacritic removal condition" Ayoola &
    Olukanmi (2026) state they evaluated `mT5_base_yoruba_adr` on.

    **`split="train"` is intentionally not supported.** This is a real,
    considered scope decision, not an oversight: T8c's actual calibration
    check (see `scripts/kaggle/reproduce_ayoola_yad/`) evaluates the
    pre-existing, already-fine-tuned `Davlan/mT5_base_yoruba_adr` checkpoint
    directly -- Ayoola & Olukanmi's paper surveys pre-existing models rather
    than training new ones (confirmed: that checkpoint's own model card cites
    two much earlier papers, 2003.10564 and 2103.08647, and was fine-tuned on
    JW300 + Menyo-20k, not on YAD's own train split at all) -- so no training
    step in this project ever needs YAD's train data. Building full train-
    split support now would mean solving a materially harder, currently
    unneeded problem (multiple sub-corpora, several zip-compressed) on
    unverified assumptions about how they combine. If a future task needs
    YAD's train split for real, extend `SPLITS` and this docstring's
    reasoning, not silently.
    """
    raw_text = download_split(split, diacritic_condition)
    return parse_jsonl_translation_pairs(raw_text)
