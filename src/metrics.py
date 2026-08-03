"""Usage metrics helpers for the support CLI."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from src.openai_client import OpenAICompletionResult

PRICE_VERIFIED_ON = "2026-08-03"
PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-4.1-mini"
ONE_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class ModelPricing:
    """Pricing configuration for an OpenAI model."""

    input_per_million: Decimal
    cached_input_per_million: Decimal
    output_per_million: Decimal


@dataclass(frozen=True)
class UsageMetrics:
    """Serializable usage metrics attached to the CLI output."""

    requested_model: str
    response_model: str
    prompt_variant: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    finish_reason: str


# Verified on 2026-08-03 against the official OpenAI GPT-4.1 mini model page.
MODEL_PRICING = {
    "gpt-4.1-mini": ModelPricing(
        input_per_million=Decimal("0.40"),
        cached_input_per_million=Decimal("0.10"),
        output_per_million=Decimal("1.60"),
    )
}


def _validate_non_negative_int(value: object, field_name: str) -> int:
    """Return a non-negative int or raise a clear validation error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} debe ser un entero mayor o igual a 0.")

    return value


def get_model_pricing(model_name: str) -> ModelPricing:
    """Return the pricing configuration for a supported model."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("El nombre del modelo debe ser un string no vacío.")

    pricing = MODEL_PRICING.get(model_name)
    if pricing is None:
        raise ValueError(f"No hay precios configurados para el modelo: {model_name}")

    return pricing


def calculate_estimated_cost_usd(
    *,
    prompt_tokens: int,
    cached_prompt_tokens: int,
    completion_tokens: int,
    pricing: ModelPricing,
) -> Decimal:
    """Calculate the estimated request cost using API-reported token usage."""
    prompt_tokens = _validate_non_negative_int(prompt_tokens, "prompt_tokens")
    cached_prompt_tokens = _validate_non_negative_int(
        cached_prompt_tokens, "cached_prompt_tokens"
    )
    completion_tokens = _validate_non_negative_int(
        completion_tokens, "completion_tokens"
    )

    if cached_prompt_tokens > prompt_tokens:
        raise ValueError("cached_prompt_tokens no puede superar prompt_tokens.")

    uncached_prompt_tokens = prompt_tokens - cached_prompt_tokens

    return (
        Decimal(uncached_prompt_tokens) * pricing.input_per_million
        + Decimal(cached_prompt_tokens) * pricing.cached_input_per_million
        + Decimal(completion_tokens) * pricing.output_per_million
    ) / ONE_MILLION


def build_usage_metrics(
    result: OpenAICompletionResult,
    *,
    prompt_variant: str,
) -> UsageMetrics:
    """Build the serializable metrics payload for the CLI output."""
    if not isinstance(prompt_variant, str) or not prompt_variant.strip():
        raise ValueError("prompt_variant debe ser un string no vacío.")

    pricing = get_model_pricing(result.requested_model)
    estimated_cost_usd = calculate_estimated_cost_usd(
        prompt_tokens=result.prompt_tokens,
        cached_prompt_tokens=result.cached_prompt_tokens,
        completion_tokens=result.completion_tokens,
        pricing=pricing,
    )
    rounded_latency_ms = float(
        Decimal(str(result.latency_ms)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    )
    rounded_estimated_cost_usd = float(
        estimated_cost_usd.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
    )

    return UsageMetrics(
        requested_model=result.requested_model,
        response_model=result.response_model,
        prompt_variant=prompt_variant,
        prompt_tokens=result.prompt_tokens,
        cached_prompt_tokens=result.cached_prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        latency_ms=rounded_latency_ms,
        estimated_cost_usd=rounded_estimated_cost_usd,
        finish_reason=result.finish_reason,
    )
