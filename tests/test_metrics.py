from __future__ import annotations

import re
from decimal import Decimal

import pytest

from src.metrics import (
    PRICE_SOURCE,
    PRICE_VERIFIED_ON,
    UsageMetrics,
    build_usage_metrics,
    calculate_estimated_cost_usd,
    get_model_pricing,
)
from src.openai_client import OpenAICompletionResult


def make_completion_result(
    *,
    requested_model: str = "gpt-4.1-mini",
    response_model: str = "gpt-4.1-mini-2025-04-14",
    finish_reason: str = "stop",
    prompt_tokens: int = 120,
    cached_prompt_tokens: int = 80,
    completion_tokens: int = 20,
    total_tokens: int = 140,
    latency_ms: float = 123.456,
) -> OpenAICompletionResult:
    return OpenAICompletionResult(
        raw_content='{"answer":"ok","confidence":1,"actions":[]}',
        requested_model=requested_model,
        response_model=response_model,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def test_get_model_pricing_returns_expected_values() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    assert pricing.input_per_million == Decimal("0.40")
    assert pricing.cached_input_per_million == Decimal("0.10")
    assert pricing.output_per_million == Decimal("1.60")
    assert PRICE_VERIFIED_ON == "2026-08-03"
    assert PRICE_SOURCE == "https://developers.openai.com/api/docs/models/gpt-4.1-mini"


def test_get_model_pricing_rejects_unknown_model() -> None:
    with pytest.raises(
        ValueError,
        match=re.escape("No hay precios configurados para el modelo: gpt-4.1"),
    ):
        get_model_pricing("gpt-4.1")


def test_calculate_estimated_cost_usd_without_cache() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    cost = calculate_estimated_cost_usd(
        prompt_tokens=10,
        cached_prompt_tokens=0,
        completion_tokens=5,
        pricing=pricing,
    )

    assert cost == Decimal("0.000012")


def test_calculate_estimated_cost_usd_with_cache() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    cost = calculate_estimated_cost_usd(
        prompt_tokens=100,
        cached_prompt_tokens=40,
        completion_tokens=50,
        pricing=pricing,
    )

    assert cost == Decimal("0.000108")


def test_calculate_estimated_cost_usd_accepts_all_zero_tokens() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    cost = calculate_estimated_cost_usd(
        prompt_tokens=0,
        cached_prompt_tokens=0,
        completion_tokens=0,
        pricing=pricing,
    )

    assert cost == Decimal("0")


def test_calculate_estimated_cost_usd_preserves_small_values_without_rounding() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    cost = calculate_estimated_cost_usd(
        prompt_tokens=1,
        cached_prompt_tokens=0,
        completion_tokens=0,
        pricing=pricing,
    )

    assert cost == Decimal("0.0000004")


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        (
            {
                "prompt_tokens": "10",
                "cached_prompt_tokens": 0,
                "completion_tokens": 1,
            },
            "prompt_tokens debe ser un entero mayor o igual a 0.",
        ),
        (
            {
                "prompt_tokens": True,
                "cached_prompt_tokens": 0,
                "completion_tokens": 1,
            },
            "prompt_tokens debe ser un entero mayor o igual a 0.",
        ),
        (
            {
                "prompt_tokens": 10,
                "cached_prompt_tokens": False,
                "completion_tokens": 1,
            },
            "cached_prompt_tokens debe ser un entero mayor o igual a 0.",
        ),
        (
            {
                "prompt_tokens": 10,
                "cached_prompt_tokens": 0,
                "completion_tokens": -1,
            },
            "completion_tokens debe ser un entero mayor o igual a 0.",
        ),
    ],
)
def test_calculate_estimated_cost_usd_rejects_invalid_tokens(
    kwargs: dict[str, object],
    expected_message: str,
) -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        calculate_estimated_cost_usd(pricing=pricing, **kwargs)


def test_calculate_estimated_cost_usd_rejects_cached_tokens_greater_than_prompt_tokens() -> None:
    pricing = get_model_pricing("gpt-4.1-mini")

    with pytest.raises(
        ValueError,
        match=re.escape("cached_prompt_tokens no puede superar prompt_tokens."),
    ):
        calculate_estimated_cost_usd(
            prompt_tokens=5,
            cached_prompt_tokens=6,
            completion_tokens=1,
            pricing=pricing,
        )


def test_build_usage_metrics_rejects_empty_prompt_variant() -> None:
    with pytest.raises(
        ValueError, match=re.escape("prompt_variant debe ser un string no vacío.")
    ):
        build_usage_metrics(make_completion_result(), prompt_variant="   ")


def test_build_usage_metrics_rounds_latency_and_cost() -> None:
    result = make_completion_result(
        prompt_tokens=1,
        cached_prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        latency_ms=123.4567,
    )

    metrics = build_usage_metrics(result, prompt_variant="few_shot")

    assert metrics.latency_ms == 123.46
    assert metrics.estimated_cost_usd == 0.0000017


def test_build_usage_metrics_returns_expected_dataclass() -> None:
    result = make_completion_result()

    metrics = build_usage_metrics(result, prompt_variant="few_shot")

    assert metrics == UsageMetrics(
        requested_model="gpt-4.1-mini",
        response_model="gpt-4.1-mini-2025-04-14",
        prompt_variant="few_shot",
        prompt_tokens=120,
        cached_prompt_tokens=80,
        completion_tokens=20,
        total_tokens=140,
        latency_ms=123.46,
        estimated_cost_usd=0.000056,
        finish_reason="stop",
    )
