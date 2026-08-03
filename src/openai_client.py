"""Minimal OpenAI client helpers for the support CLI."""

from __future__ import annotations

from dataclasses import dataclass
import time

from openai import OpenAI


@dataclass(frozen=True)
class OpenAICompletionResult:
    """Structured result returned by the OpenAI Chat Completions API."""

    raw_content: str
    requested_model: str
    response_model: str
    finish_reason: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


def create_openai_client(api_key: str) -> OpenAI:
    """Create an OpenAI client with the provided API key."""
    return OpenAI(api_key=api_key)


def _validate_non_empty_string(value: object, field_name: str) -> str:
    """Return a non-empty string or raise a clear validation error."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"OpenAI devolvió {field_name} inválido.")

    return value


def _validate_non_negative_int(value: object, field_name: str) -> int:
    """Return a non-negative int or raise a clear validation error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"OpenAI devolvió {field_name} inválido.")

    return value


def _extract_cached_prompt_tokens(prompt_tokens_details: object, prompt_tokens: int) -> int:
    """Extract cached prompt tokens, using zero when the API omits the details."""
    if prompt_tokens_details is None:
        return 0

    cached_tokens = getattr(prompt_tokens_details, "cached_tokens", None)
    if cached_tokens is None:
        return 0

    cached_prompt_tokens = _validate_non_negative_int(
        cached_tokens, "cached_prompt_tokens"
    )
    if cached_prompt_tokens > prompt_tokens:
        raise ValueError("OpenAI devolvió cached_prompt_tokens mayor que prompt_tokens.")

    return cached_prompt_tokens


def _extract_usage_metrics(completion: object) -> tuple[int, int, int, int]:
    """Extract usage metrics from a completion object."""
    usage = getattr(completion, "usage", None)
    if usage is None:
        raise ValueError("OpenAI no devolvió métricas de uso en la respuesta.")

    prompt_tokens = _validate_non_negative_int(
        getattr(usage, "prompt_tokens", None), "prompt_tokens"
    )
    completion_tokens = _validate_non_negative_int(
        getattr(usage, "completion_tokens", None), "completion_tokens"
    )
    total_tokens = _validate_non_negative_int(
        getattr(usage, "total_tokens", None), "total_tokens"
    )
    cached_prompt_tokens = _extract_cached_prompt_tokens(
        getattr(usage, "prompt_tokens_details", None), prompt_tokens
    )

    return prompt_tokens, cached_prompt_tokens, completion_tokens, total_tokens


def request_support_response(
    client: OpenAI,
    *,
    model: str,
    system_prompt: str,
    ticket: str,
) -> OpenAICompletionResult:
    """Send the support ticket to OpenAI and return the structured response."""
    start_time = time.perf_counter()
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket},
        ],
        temperature=0.0,
        max_completion_tokens=250,
    )
    end_time = time.perf_counter()

    if not completion.choices:
        raise ValueError("OpenAI no devolvió ninguna respuesta.")

    choice = completion.choices[0]
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("OpenAI devolvió una respuesta vacía.")

    response_model = _validate_non_empty_string(
        getattr(completion, "model", None), "response_model"
    )
    finish_reason = _validate_non_empty_string(
        getattr(choice, "finish_reason", None), "finish_reason"
    )
    prompt_tokens, cached_prompt_tokens, completion_tokens, total_tokens = (
        _extract_usage_metrics(completion)
    )

    return OpenAICompletionResult(
        raw_content=content,
        requested_model=model,
        response_model=response_model,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=(end_time - start_time) * 1000,
    )
