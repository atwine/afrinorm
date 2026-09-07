# T8b — Zero-shot LLM baseline via OpenRouter

**Difficulty:** medium. **Follows a Tier 3-style split, but for an API key instead of Kaggle —
read "The split for this task" below before starting.** **Files touched:**
`scripts/zeroshot_llm/` (new, plain script — not a Kaggle kernel, this needs no GPU), plus
tests.

## Background

See [GitHub issue #5](https://github.com/atwine/afrinorm/issues/5) for the full request — this
brief covers only its second item: a zero/few-shot LLM baseline, prompting a general-purpose
model with no fine-tuning and scoring it with AfriNorm's own harness.

Why this matters beyond "another baseline": `docs/design.html` cites two papers that disagree —
Ayoola et al. (2026) found a small specialized model narrowly beat GPT-5.2 and Gemini 3.1 Pro on
a Yorùbá diacritization benchmark, while Toyin, Magdy, and Aldarmaki (2026) found many
off-the-shelf LLMs *outperform* specialized models on a different Yorùbá evaluation. AfriNorm's
own zero-shot baseline is the evidence that answers this question for *this* benchmark, on
*these* 5 languages — not just another number in a table.

## The split for this task

This isn't Kaggle, but the same reasoning from `TIER3_PROTOCOL.md` applies: calling a paid LLM
API is a real external action spending real (if small) money, so **you write the script, Claude
runs it for real.**

- Write the full prompting + scoring script. It should read its API key from an environment
  variable (`OPENROUTER_API_KEY`) — **never hardcode a key, never ask the user for one directly,
  never commit `.env`** (it's already gitignored — leave it that way).
- You do not have a real API key in your worktree. Write the script so it **fails loudly and
  clearly** if the env var is unset (a clear error message, not a silent no-op or a crash deep in
  an HTTP call) — that's how you and Claude will both know the "no real key" path is working
  correctly without spending anything.
- **Do not make real API calls yourself**, even to "test that it works" — you don't have a key
  to do that with anyway. Test the parts that don't need a real call: prompt construction,
  response parsing (against a hand-written fake response), the scoring step (against fake
  predictions), and the missing-key error path.
- Report `done` the same way Tier 3 Kaggle tasks do: "script ready for Claude to run" — Claude
  will run a small smoke test first (a handful of sentences, not the full eval set) to sanity
  check cost and correctness before committing to a full run.

## What to do

1. **Model selection stays configurable, not hardcoded.** Take the model name as a parameter
   (CLI flag or function argument), defaulting to something inexpensive
   (e.g. `openai/gpt-5.2-mini` or similar via OpenRouter's model catalog — check
   [openrouter.ai/models](https://openrouter.ai/models) for what's actually available and
   priced at the time you write this, since this catalog changes). Also support pointing it at
   `openai/gpt-5.2` and `google/gemini-3.1-pro` specifically — the same models Ayoola et al.
   compared against — so Claude can run either the cheap version or the paper-matching version
   depending on what the user decides after seeing a cost estimate.
2. **Prompt design**: zero-shot instruction to restore diacritics on undiacritized input text,
   in the target language. Keep the prompt itself simple and auditable (log/print it, don't
   bury it in string concatenation across multiple functions) — a reviewer should be able to see
   exactly what was sent to the model.
3. **API calls**: use OpenRouter's OpenAI-compatible chat completions endpoint
   (`https://openrouter.ai/api/v1/chat/completions`) via plain `requests` (already an indirect
   dependency via `huggingface_hub` — check before adding a new one) rather than pulling in the
   full `openai` SDK for one endpoint. Read the key from `os.environ["OPENROUTER_API_KEY"]`.
4. **Batching / rate limits / cost control**: don't fire unbounded concurrent requests. A simple
   sequential loop with a small delay, or modest batching, is fine — this is a one-off baseline
   run, not a production service. Print running progress (e.g. "23/500 sentences") since a full
   run across 5 languages could take a while and Claude will be watching it run.
5. **Scoring**: same as T8a — score with `afrinorm.eval.metrics.evaluate_all`, on the same test
   split each language's ByT5 numbers were scored on, so it's a fair comparison.
6. **Cost estimation helper**: add a `--dry-run` (or equivalent) mode that counts how many
   sentences/tokens would be sent and estimates cost from OpenRouter's published per-model
   pricing, without making any real calls. This is what Claude will use to give the user a real
   number before committing to a paid run.
7. **Output**: write results to a JSON file per language/model combination, following the same
   shape convention as `results/*.json` (see `results/README.md`) — include the model name and
   prompt used in the output so it's self-documenting later.

## Tests

- Prompt construction: given a sample input, assert the prompt contains the expected
  instruction and text.
- Response parsing: given a hand-written fake API response (matching OpenRouter's real JSON
  shape), assert the restored text is extracted correctly.
- Missing-key path: assert a clear, specific error (not a bare exception) when
  `OPENROUTER_API_KEY` is unset.
- `--dry-run` cost estimation: given a small fake dataset and a fake per-token price, assert the
  estimate is arithmetically correct.

## Done means (for your part)

- The script exists, defaults to a cheap model, and supports pointing at the two
  paper-matching models explicitly.
- It fails clearly and immediately if `OPENROUTER_API_KEY` is unset — verified by a test, not
  just by inspection.
- `--dry-run` mode works and is tested; no code path in your tests makes a real network call.
- `ruff check .` and `pytest` (for everything testable without a real key) pass.
- Your `TASKS.md` report says "script ready for Claude to run" and explicitly confirms you did
  **not** make any real API calls.
