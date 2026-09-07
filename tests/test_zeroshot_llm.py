"""Unit tests for scripts/zeroshot_llm/zeroshot_llm.py.

Per handoff/tasks/t8b-zeroshot-llm-baseline.md: no test here makes a real network
call, and none needs OPENROUTER_API_KEY to be set to a real value. Only the parts
that don't need a real call are tested: prompt construction, response parsing
(against a hand-written fake response matching OpenRouter's real JSON shape), the
missing-key error path, and --dry-run's cost-estimation arithmetic.
"""

import sys
from pathlib import Path

import pytest

from afrinorm.data.afriadr import AfriADRExample

# The script lives under scripts/, not src/, so it isn't on the package path --
# same pattern tests/test_validation_diagnostics.py (T7) uses for its Kaggle script.
_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "zeroshot_llm"
sys.path.insert(0, str(_SCRIPT_DIR))

from zeroshot_llm import (
    MissingAPIKeyError,
    OpenRouterResponseError,
    build_prompt,
    estimate_cost,
    estimate_tokens,
    get_api_key,
    output_path,
    parse_response,
)


def test_build_prompt_contains_language_name_and_input_text():
    prompt = build_prompt("Mo lo si oko", "Yoruba")
    assert "Yoruba" in prompt
    assert "Mo lo si oko" in prompt


def test_build_prompt_contains_the_restoration_instruction():
    prompt = build_prompt("some text", "Wolof")
    assert "diacrit" in prompt.lower()
    assert "restore" in prompt.lower()


def test_build_prompt_is_a_single_template_not_per_language_branching():
    # Same template, different language name substituted -- confirms build_prompt
    # doesn't special-case languages (task brief: "keep the prompt itself simple").
    yor_prompt = build_prompt("x", "Yoruba")
    wol_prompt = build_prompt("x", "Wolof")
    assert yor_prompt.replace("Yoruba", "Wolof") == wol_prompt


def test_parse_response_extracts_content_matching_openrouter_real_json_shape():
    # Shape taken directly from OpenRouter's own documented example response
    # (openrouter.ai/docs/api-reference/chat-completion): choices[0].message.content.
    fake_response = {
        "id": "chatcmpl-123",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "  Màmá ò gbàgbọ́  "},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
    }
    assert parse_response(fake_response) == "Màmá ò gbàgbọ́"


def test_parse_response_raises_clear_error_on_missing_choices():
    with pytest.raises(OpenRouterResponseError):
        parse_response({"id": "chatcmpl-123", "choices": []})


def test_parse_response_raises_clear_error_on_malformed_shape():
    with pytest.raises(OpenRouterResponseError):
        parse_response({"error": {"code": 402, "message": "Insufficient credits"}})


def test_get_api_key_raises_specific_error_when_unset(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        get_api_key()


def test_get_api_key_returns_the_value_when_set(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake-test-key")
    assert get_api_key() == "sk-or-fake-test-key"


def test_estimate_tokens_uses_four_chars_per_token_rule_of_thumb():
    # 16 characters / 4 = exactly 4 tokens (OpenAI's own published rule of thumb).
    assert estimate_tokens("a" * 16) == 4


def test_estimate_tokens_rounds_and_has_a_floor_of_one():
    assert estimate_tokens("") == 1  # floor, never zero
    assert estimate_tokens("abc") == 1  # round(3/4) = round(0.75) = 1


def test_estimate_cost_arithmetic_is_correct_against_a_fake_price():
    # Two examples with hand-picked lengths so token counts are exact multiples of 4.
    examples = [
        AfriADRExample(text="a" * 8, target="b" * 4),   # prompt template + 8 text chars
        AfriADRExample(text="a" * 8, target="b" * 12),
    ]
    language_name = "Wolof"
    prompt_price = 1.0  # $1/token -- deliberately simple, not a real OpenRouter price
    completion_price = 2.0  # $2/token

    result = estimate_cost(examples, language_name, prompt_price, completion_price)

    # Recompute independently from the same building blocks the function uses, so
    # this test would catch a real arithmetic bug rather than just re-deriving the
    # implementation.
    expected_prompt_tokens = sum(
        estimate_tokens(build_prompt(ex.text, language_name)) for ex in examples
    )
    expected_completion_tokens = sum(estimate_tokens(ex.target) for ex in examples)

    assert result["n_examples"] == 2
    assert result["estimated_prompt_tokens"] == expected_prompt_tokens
    assert result["estimated_completion_tokens"] == expected_completion_tokens
    assert result["estimated_prompt_cost_usd"] == pytest.approx(
        expected_prompt_tokens * prompt_price
    )
    assert result["estimated_completion_cost_usd"] == pytest.approx(
        expected_completion_tokens * completion_price
    )
    assert result["estimated_total_cost_usd"] == pytest.approx(
        expected_prompt_tokens * prompt_price + expected_completion_tokens * completion_price
    )


def test_estimate_cost_empty_examples_is_zero_cost():
    result = estimate_cost([], "Fon", prompt_price_per_token=5.0, completion_price_per_token=5.0)
    assert result["n_examples"] == 0
    assert result["estimated_total_cost_usd"] == 0.0


def test_output_path_sanitizes_model_slug_for_filesystem_safety():
    path = output_path(Path("results/zeroshot_llm"), "yor", "openai/gpt-5.2")
    assert path == Path("results/zeroshot_llm/zeroshot_llm_yor_openai__gpt-5.2.json")


def test_output_path_is_distinct_per_language_and_model():
    base = Path("results/zeroshot_llm")
    p1 = output_path(base, "yor", "openai/gpt-5-mini")
    p2 = output_path(base, "wol", "openai/gpt-5-mini")
    p3 = output_path(base, "yor", "google/gemini-3.1-pro-preview")
    assert len({p1, p2, p3}) == 3
