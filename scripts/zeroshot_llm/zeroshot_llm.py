"""Zero-shot LLM baseline for diacritic restoration, via OpenRouter -- part 2 of
GitHub issue #5.

Background: docs/design.html cites two papers that disagree about whether general-
purpose LLMs can match specialized diacritization models. Ayoola et al. (2026) found
a small specialized model narrowly beat GPT-5.2 and Gemini 3.1 Pro on a Yorùbá
diacritization benchmark; Toyin, Magdy, and Aldarmaki (2026) found many off-the-shelf
LLMs *outperform* specialized models on a different Yorùbá evaluation. This script is
AfriNorm's own zero-shot baseline -- the evidence that answers the question for THIS
benchmark (AfriADR), on THESE 5 languages, scored with the same harness
(afrinorm.eval.metrics.evaluate_all) the fine-tuned ByT5 numbers were scored with.

THE SPLIT FOR THIS TASK (see handoff/tasks/t8b-zeroshot-llm-baseline.md and the same
reasoning in handoff/TIER3_PROTOCOL.md): calling a paid LLM API is a real external
action spending real money, so this script is written by the assigned agent but run
for real only by Claude. Concretely, this means:
  - No real API calls are made by writing or importing this module. `call_openrouter`
    and `fetch_model_pricing` only run when explicitly invoked from `main()`.
  - The API key is read from the OPENROUTER_API_KEY environment variable -- never
    hardcoded, never prompted for -- and the real-run path fails immediately with a
    clear, specific error if it's unset (see `get_api_key`). This lets both the agent
    that wrote this script and Claude confirm the "no real key" path works correctly
    without spending anything.
  - `--dry-run` estimates cost (sentences/tokens in, published per-token pricing out)
    without ever calling the paid chat-completions endpoint, so a real run only
    happens after someone has seen the cost estimate.

Usage (Claude, after review):
    python scripts/zeroshot_llm/zeroshot_llm.py --dry-run --langs yor
    $env:OPENROUTER_API_KEY = "..."
    python scripts/zeroshot_llm/zeroshot_llm.py --langs yor --max-examples 10   # smoke test
    python scripts/zeroshot_llm/zeroshot_llm.py --langs yor                     # full run
    python scripts/zeroshot_llm/zeroshot_llm.py --model openai/gpt-5.2 --langs yor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from afrinorm.data.afriadr import LANGUAGES, SPLITS, AfriADRExample, load_split
from afrinorm.data.config import load_all_language_configs
from afrinorm.eval.metrics import compute_truncation_rate, evaluate_all

CONFIGS_DIR = Path(__file__).parent.parent.parent / "configs" / "languages"
OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# Model catalog note (verified directly against the live, public, unauthenticated
# https://openrouter.ai/api/v1/models endpoint on 2026-09-07 -- the date this script
# was written, per the task brief's own warning that "this catalog changes"):
#
# - DEFAULT_MODEL: a cheap, currently-listed general-purpose model, for smoke tests
#   and low-cost full runs. $0.25/M prompt tokens, $2/M completion tokens at the time
#   of writing.
# - PAPER_MODEL_GPT: matches Ayoola et al.'s "GPT-5.2" comparison. The bare
#   "openai/gpt-5.2" slug does exist on OpenRouter today.
# - PAPER_MODEL_GEMINI: matches Ayoola et al.'s "Gemini 3.1 Pro" comparison. NOTE: the
#   bare "google/gemini-3.1-pro" slug does NOT exist on OpenRouter's current catalog --
#   only "google/gemini-3.1-pro-preview" (plus ":batch"/"-customtools" variants) does.
#   This is exactly the kind of catalog drift the task brief warned about; re-check
#   https://openrouter.ai/models before a real run in case it has moved again.
#
# Re-verify both before spending money -- OpenRouter's catalog rotates model slugs and
# prices; nothing here should be trusted as current without a fresh check.
DEFAULT_MODEL = "openai/gpt-5-mini"
PAPER_MODEL_GPT = "openai/gpt-5.2"
PAPER_MODEL_GEMINI = "google/gemini-3.1-pro-preview"

PROMPT_TEMPLATE = (
    "You will be given a sentence in {language_name}, written without diacritical "
    "marks (accents, tone marks, and other combining marks above or below letters).\n"
    "Restore the sentence to its fully diacritized form: add every diacritic mark a "
    "native speaker of {language_name} would expect, without changing, adding, or "
    "removing any base letters, words, or punctuation.\n"
    "Respond with ONLY the restored sentence -- no explanation, no quotation marks, "
    "no extra commentary.\n\n"
    "Undiacritized sentence: {text}"
)


class MissingAPIKeyError(RuntimeError):
    """Raised when OPENROUTER_API_KEY isn't set in the environment."""


class OpenRouterResponseError(RuntimeError):
    """Raised when an OpenRouter chat-completion response doesn't have the expected shape."""


def get_api_key(*, required: bool = True) -> str:
    """Read the OpenRouter API key from the environment. Fails immediately with a
    clear, specific error if it's unset and `required` is True, rather than a silent
    no-op or a crash deep inside an HTTP call -- see the module docstring's "split
    for this task" section. `required=False` is for a self-hosted --base-url (e.g. a
    local vLLM server) that doesn't need OpenRouter's key at all -- see call_chat_api.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key and required:
        raise MissingAPIKeyError(
            "OPENROUTER_API_KEY is not set. This script calls a paid OpenRouter API "
            "and will not run without a real key. Set the environment variable before "
            "invoking it, e.g. (PowerShell) $env:OPENROUTER_API_KEY = '...' or (bash) "
            "export OPENROUTER_API_KEY=.... Never hardcode a key in this file, never "
            "commit .env, and never ask the user for the key directly -- use "
            "--dry-run instead if you only need a cost estimate, which needs no key."
        )
    return api_key


def load_language_names() -> dict[str, str]:
    """Map each AfriADR ISO code to a human-readable language name for the prompt,
    sourced from configs/languages/*.yaml's own `language` field rather than a
    second, hand-maintained mapping that could drift from the real configs.
    """
    configs = load_all_language_configs(CONFIGS_DIR)
    return {iso: cfg.language.capitalize() for iso, cfg in configs.items()}


def build_prompt(text: str, language_name: str) -> str:
    """Build the zero-shot diacritic-restoration instruction sent to the model.

    Deliberately a single template (PROMPT_TEMPLATE) filled in by one function, not
    built up piecemeal across multiple call sites -- a reviewer should be able to see
    exactly what's sent to the model by reading this one place (task brief: "keep the
    prompt itself simple and auditable").
    """
    return PROMPT_TEMPLATE.format(language_name=language_name, text=text)


def parse_response(response_json: dict) -> str:
    """Extract the restored-text string from an OpenRouter chat-completion response
    (OpenAI-compatible shape: response["choices"][0]["message"]["content"]). Raises a
    specific, descriptive error rather than letting a bare KeyError/IndexError
    surface if the response doesn't have the expected shape (e.g. a moderation
    refusal, an empty choices list, or an API error body that still returned HTTP
    200 for some provider).
    """
    try:
        content = response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise OpenRouterResponseError(
            f"Unexpected OpenRouter response shape (expected "
            f"choices[0].message.content): {response_json!r}"
        ) from e
    if not isinstance(content, str):
        raise OpenRouterResponseError(
            f"Expected string content in the response, got "
            f"{type(content).__name__}: {content!r}"
        )
    return content.strip()


def call_chat_api(
    prompt: str,
    model: str,
    api_key: str,
    base_url: str = OPENROUTER_CHAT_COMPLETIONS_URL,
    timeout: float = 60.0,
) -> dict:
    """POST one zero-shot chat-completion request to an OpenAI-compatible endpoint
    and return the parsed JSON body. Plain `requests` (already an indirect dependency
    via huggingface_hub -- confirmed installed, no new dependency needed), not the
    full `openai` SDK, for one endpoint (task brief item 3).

    Works against OpenRouter (default `base_url`) or any other OpenAI-compatible
    endpoint -- e.g. a self-hosted vLLM server, which exposes the same
    `/v1/chat/completions` request/response shape and typically needs no API key at
    all. The `Authorization` header is only sent when `api_key` is non-empty, so a
    local server call never needs a real key (see `get_api_key(required=False)`).
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.post(
            base_url,
            headers=headers,
            json={"model": model, "messages": [{"role": "user", "content": prompt}]},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Chat-completion request failed for model {model!r} at {base_url!r}: {e}"
        ) from e
    return response.json()


# Backwards-compatible alias -- call_openrouter was the original (OpenRouter-only)
# name; kept so any existing caller/import doesn't break.
call_openrouter = call_chat_api


def load_checkpoint(checkpoint_path: Path) -> dict[int, str]:
    """Load already-completed {index: hypothesis} pairs from a checkpoint file, if
    one exists. Each line is one JSON object written incrementally by
    restore_diacritics_zeroshot -- see that function's docstring for why this
    exists: a paid API call that already happened and returned real output must
    never be thrown away just because the process is interrupted afterward
    (confirmed the hard way: a run stopped mid-language before this existed lost
    every already-paid-for completion, since nothing was written until the whole
    language finished).
    """
    if not checkpoint_path.exists():
        return {}
    completed: dict[int, str] = {}
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            completed[row["index"]] = row["hypothesis"]
    return completed


def restore_diacritics_zeroshot(
    examples: list[AfriADRExample],
    language_name: str,
    model: str,
    api_key: str,
    delay_seconds: float = 0.5,
    timeout: float = 60.0,
    base_url: str = OPENROUTER_CHAT_COMPLETIONS_URL,
    checkpoint_path: Path | None = None,
) -> list[str]:
    """Sequentially restore diacritics for each example -- a simple loop with a
    small delay between requests, not unbounded concurrency (task brief item 4: this
    is a one-off baseline run, not a production service). Prints progress and the
    first prompt sent, in full, for audit. `base_url` defaults to OpenRouter but
    works against any OpenAI-compatible endpoint (see call_chat_api).

    If `checkpoint_path` is given, every example's result is appended to it as one
    JSON line **immediately** after the API call returns -- before the next call is
    made -- and any indices already present in that file (from a prior run that was
    interrupted, e.g. hit a rate/credit limit or was deliberately stopped) are
    reused instead of re-requested. This is a real-money guarantee, not just a
    convenience: a paid completion that already happened is never discarded again,
    and resuming never pays twice for the same sentence.
    """
    already_completed = load_checkpoint(checkpoint_path) if checkpoint_path else {}
    if already_completed:
        print(f"  Resuming from checkpoint: {len(already_completed)} example(s) already done.")
    if checkpoint_path is not None:
        # Unconditional: a fresh run (no prior checkpoint) still needs this directory
        # to exist before opening checkpoint_path for append below -- code review
        # finding, this was previously gated behind `if already_completed`, so a
        # genuinely fresh run into a not-yet-created directory raised
        # FileNotFoundError (masked in practice by main()'s own output_dir.mkdir()
        # call, but a real bug in this function called directly).
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    hypotheses: list[str] = []
    n = len(examples)
    checkpoint_file = checkpoint_path.open("a", encoding="utf-8") if checkpoint_path else None
    try:
        for i, example in enumerate(examples, start=1):
            index = i - 1
            if index in already_completed:
                hypotheses.append(already_completed[index])
                print(f"  {i}/{n} sentences done (from checkpoint)", end="\r" if i < n else "\n")
                continue
            prompt = build_prompt(example.text, language_name)
            if i == 1:
                print(
                    f"  Example prompt sent to the model (language={language_name}, "
                    f"model={model}):\n{'-' * 60}\n{prompt}\n{'-' * 60}"
                )
            response_json = call_chat_api(
                prompt, model, api_key, base_url=base_url, timeout=timeout
            )
            hypothesis = parse_response(response_json)
            hypotheses.append(hypothesis)
            if checkpoint_file is not None:
                checkpoint_file.write(
                    json.dumps({"index": index, "hypothesis": hypothesis}, ensure_ascii=False) + "\n"
                )
                checkpoint_file.flush()
            print(f"  {i}/{n} sentences done", end="\r" if i < n else "\n")
            if i < n:
                time.sleep(delay_seconds)
    finally:
        if checkpoint_file is not None:
            checkpoint_file.close()
    return hypotheses


def estimate_tokens(text: str) -> int:
    """Rough token-count estimate for cost planning: ~4 characters per token, OpenAI's
    own published rule of thumb for English-like text
    (https://help.openai.com/en/articles/4936856-tokens-count-them). Not exact --
    real tokenization is provider- and language-specific, and none of the models this
    script targets expose a local tokenizer without an extra dependency or a real API
    call -- but this is only ever used for a before-you-pay estimate, not billing.
    """
    return max(1, round(len(text) / 4))


def estimate_cost(
    examples: list[AfriADRExample],
    language_name: str,
    prompt_price_per_token: float,
    completion_price_per_token: float,
) -> dict:
    """Estimate the $ cost of a full zero-shot run over `examples`, with no real API
    calls. Prompt-token count is estimated from the actual prompt each example would
    produce (build_prompt); completion-token count is estimated from each example's
    reference `target` length, since AfriADR is a labeled dataset and the reference
    is a reasonable proxy for how long the restored output should be.
    """
    total_prompt_tokens = sum(
        estimate_tokens(build_prompt(ex.text, language_name)) for ex in examples
    )
    total_completion_tokens = sum(estimate_tokens(ex.target) for ex in examples)
    prompt_cost = total_prompt_tokens * prompt_price_per_token
    completion_cost = total_completion_tokens * completion_price_per_token
    return {
        "n_examples": len(examples),
        "estimated_prompt_tokens": total_prompt_tokens,
        "estimated_completion_tokens": total_completion_tokens,
        "prompt_price_per_token": prompt_price_per_token,
        "completion_price_per_token": completion_price_per_token,
        "estimated_prompt_cost_usd": prompt_cost,
        "estimated_completion_cost_usd": completion_cost,
        "estimated_total_cost_usd": prompt_cost + completion_cost,
    }


def fetch_model_pricing(model: str, timeout: float = 30.0) -> tuple[float, float]:
    """Fetch a model's current per-token (prompt, completion) pricing from
    OpenRouter's public /api/v1/models catalog. This endpoint is public and
    unauthenticated (confirmed directly, no API key sent or required) and returns no
    completion content, so calling it is not "a real API call" in the sense the task
    brief means (a paid chat-completion) -- it costs nothing and commits to nothing.
    Used by --dry-run so the estimate reflects current pricing instead of a
    hardcoded, possibly-stale number; pass --prompt-price-per-token/
    --completion-price-per-token explicitly to skip this network call entirely.
    """
    response = requests.get(OPENROUTER_MODELS_URL, timeout=timeout)
    response.raise_for_status()
    for entry in response.json().get("data", []):
        if entry.get("id") == model:
            pricing = entry.get("pricing", {})
            return float(pricing["prompt"]), float(pricing["completion"])
    raise ValueError(
        f"Model {model!r} not found in OpenRouter's current model catalog "
        f"({OPENROUTER_MODELS_URL}). Check https://openrouter.ai/models for the "
        f"correct current slug -- catalogs rotate and ids get renamed/versioned over "
        f"time (see PAPER_MODEL_GEMINI's comment above for a concrete example)."
    )


def run_language(
    lang: str,
    model: str,
    api_key: str,
    split: str,
    max_examples: int | None,
    delay_seconds: float,
    timeout: float,
    language_names: dict[str, str],
    base_url: str = OPENROUTER_CHAT_COMPLETIONS_URL,
    output_dir: Path | None = None,
) -> dict:
    """Run the zero-shot baseline for one language and return a result dict in the
    same shape convention as results/*.json (see results/README.md): includes the
    model name and prompt template used so the output is self-documenting.
    """
    language_name = language_names[lang]
    examples = load_split(lang, split)
    if max_examples is not None:
        examples = examples[:max_examples]
    print(
        f"\n{'=' * 60}\nLanguage: {lang} ({language_name})  split={split}  "
        f"n={len(examples)}  model={model}  base_url={base_url}\n{'=' * 60}"
    )

    checkpoint_path = checkpoint_output_path(output_dir, lang, model) if output_dir else None
    hypotheses = restore_diacritics_zeroshot(
        examples, language_name, model, api_key, delay_seconds, timeout,
        base_url=base_url, checkpoint_path=checkpoint_path,
    )
    references = [ex.target for ex in examples]

    scores = evaluate_all(references, hypotheses)
    fraction_truncated = compute_truncation_rate(references, hypotheses)
    for metric, value in scores.items():
        print(f"  {metric}: {value:.4f}")
    print(f"  fraction_truncated_under_60pct: {fraction_truncated:.4f}")

    return {
        "lang": lang,
        "language_name": language_name,
        "split": split,
        "model": model,
        "prompt_template": PROMPT_TEMPLATE,
        "n_examples": len(examples),
        "scores": scores,
        "fraction_truncated_under_60pct": fraction_truncated,
    }


def output_path(output_dir: Path, lang: str, model: str) -> Path:
    """One JSON file per language/model combination (task brief item 7) -- the model
    slug is sanitized (`/` and `:` aren't safe in filenames) but kept recognizable.
    """
    model_slug = model.replace("/", "__").replace(":", "_")
    return output_dir / f"zeroshot_llm_{lang}_{model_slug}.json"


def checkpoint_output_path(output_dir: Path, lang: str, model: str) -> Path:
    """Incremental per-sentence checkpoint file for one language/model combination
    -- see restore_diacritics_zeroshot's docstring. Kept alongside the final result
    (same naming, .jsonl instead of .json) so a resumed run finds it automatically.
    """
    model_slug = model.replace("/", "__").replace(":", "_")
    return output_dir / f".zeroshot_llm_{lang}_{model_slug}.checkpoint.jsonl"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--langs", nargs="+", choices=LANGUAGES, default=None,
        help="AfriADR language codes to run (default: all 5).",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=(
            f"OpenRouter model slug (default: {DEFAULT_MODEL!r}, a cheap "
            f"general-purpose model). Also supports the two models Ayoola et al. "
            f"compared against directly: {PAPER_MODEL_GPT!r} and "
            f"{PAPER_MODEL_GEMINI!r} (see the module-level comment for a naming "
            f"caveat on the latter)."
        ),
    )
    parser.add_argument(
        "--split", default="test", choices=SPLITS,
        help=(
            "AfriADR split to evaluate on (default: test, matching the split each "
            "language's fine-tuned ByT5 numbers were scored on, for a fair "
            "comparison)."
        ),
    )
    parser.add_argument(
        "--max-examples", type=int, default=None,
        help=(
            "Cap the number of examples per language -- e.g. for a cheap smoke test "
            "on a handful of sentences before committing to a full paid run."
        ),
    )
    parser.add_argument(
        "--output-dir", default="results/zeroshot_llm",
        help="Directory to write one results JSON per language/model combination into.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds to sleep between sequential requests (rate-limit/cost control).",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Per-request HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Estimate cost only -- makes no chat-completion calls and needs no "
            "OPENROUTER_API_KEY. Fetches current pricing from OpenRouter's public "
            "model catalog unless both price overrides below are given."
        ),
    )
    parser.add_argument(
        "--prompt-price-per-token", type=float, default=None,
        help="Skip the live pricing lookup for --dry-run; $ per prompt token.",
    )
    parser.add_argument(
        "--completion-price-per-token", type=float, default=None,
        help="Skip the live pricing lookup for --dry-run; $ per completion token.",
    )
    parser.add_argument(
        "--base-url", default=OPENROUTER_CHAT_COMPLETIONS_URL,
        help=(
            "Chat-completions endpoint (default: OpenRouter). Point this at any "
            "OpenAI-compatible endpoint instead -- e.g. a self-hosted vLLM server "
            "(http://<host>:8000/v1/chat/completions) -- to run at zero API cost. "
            "When set to a non-OpenRouter URL, OPENROUTER_API_KEY is not required "
            "and --dry-run reports zero cost without a pricing lookup, since "
            "OpenRouter's catalog has no entry for a self-hosted model."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    language_names = load_language_names()
    langs = args.langs or list(LANGUAGES)
    is_openrouter = args.base_url == OPENROUTER_CHAT_COMPLETIONS_URL

    if args.dry_run:
        print("DRY RUN -- estimating cost only, no chat-completion calls will be made.")
        if args.prompt_price_per_token is not None and args.completion_price_per_token is not None:
            prompt_price = args.prompt_price_per_token
            completion_price = args.completion_price_per_token
        elif not is_openrouter:
            # A self-hosted endpoint has no OpenRouter catalog entry to price against
            # -- it's compute you already own, so the real API cost is $0.
            print(f"base_url={args.base_url!r} is not OpenRouter -- treating as a free, self-hosted run.")
            prompt_price = completion_price = 0.0
        else:
            print(f"Fetching current pricing for {args.model!r} from OpenRouter's public catalog ...")
            prompt_price, completion_price = fetch_model_pricing(args.model)
        print(f"Pricing for {args.model!r}: ${prompt_price}/token prompt, ${completion_price}/token completion")

        grand_total = 0.0
        for lang in langs:
            examples = load_split(lang, args.split)
            if args.max_examples is not None:
                examples = examples[: args.max_examples]
            estimate = estimate_cost(examples, language_names[lang], prompt_price, completion_price)
            grand_total += estimate["estimated_total_cost_usd"]
            print(f"\n[{lang}] {json.dumps(estimate, indent=2)}")
        print(f"\nEstimated total across {len(langs)} language(s): ${grand_total:.4f}")
        return

    # Real run: fail immediately and clearly if there's no key, before touching data
    # or the network at all -- see get_api_key()'s docstring. A self-hosted --base-url
    # doesn't need OpenRouter's key at all.
    api_key = get_api_key(required=is_openrouter)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        result = run_language(
            lang, args.model, api_key, args.split, args.max_examples,
            args.delay, args.timeout, language_names, base_url=args.base_url,
            output_dir=output_dir,
        )
        path = output_path(output_dir, lang, args.model)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {path}")
        # The language finished and its real result is safely on disk -- the
        # per-sentence checkpoint (used only to survive an interruption mid-language)
        # is now redundant; remove it so a later --dry-run/directory listing isn't
        # cluttered with stale partial files for already-completed languages.
        checkpoint_output_path(output_dir, lang, args.model).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
