from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from src import openai_client

DEFAULT = object()
ABSENT = object()


def make_choice(
    content: object,
    *,
    finish_reason: object = "stop",
) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        finish_reason=finish_reason,
    )


def make_prompt_tokens_details(*, cached_tokens: object = 3) -> SimpleNamespace:
    return SimpleNamespace(cached_tokens=cached_tokens)


def make_usage(
    *,
    prompt_tokens: object = 12,
    completion_tokens: object = 4,
    total_tokens: object = 16,
    prompt_tokens_details: object = DEFAULT,
) -> SimpleNamespace:
    data: dict[str, object] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }

    if prompt_tokens_details is DEFAULT:
        data["prompt_tokens_details"] = make_prompt_tokens_details()
    elif prompt_tokens_details is not ABSENT:
        data["prompt_tokens_details"] = prompt_tokens_details

    return SimpleNamespace(**data)


def make_response(
    *,
    choices: list[object],
    model: object = "gpt-4.1-mini-2025-04-14",
    usage: object = DEFAULT,
) -> SimpleNamespace:
    data: dict[str, object] = {
        "choices": choices,
        "model": model,
    }

    if usage is DEFAULT:
        data["usage"] = make_usage()
    elif usage is not ABSENT:
        data["usage"] = usage

    return SimpleNamespace(**data)


class FakeCompletions:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response: SimpleNamespace) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(response))


def test_create_openai_client_uses_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    class FakeOpenAI:
        def __init__(self, *, api_key: str) -> None:
            captured["api_key"] = api_key

    monkeypatch.setattr(openai_client, "OpenAI", FakeOpenAI)

    client = openai_client.create_openai_client("sk-test")

    assert isinstance(client, FakeOpenAI)
    assert captured["api_key"] == "sk-test"


def test_request_support_response_returns_structured_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    perf_counter_values = iter([10.0, 10.25])
    monkeypatch.setattr(
        openai_client.time, "perf_counter", lambda: next(perf_counter_values)
    )

    response = make_response(
        choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
        usage=make_usage(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            prompt_tokens_details=make_prompt_tokens_details(cached_tokens=80),
        ),
    )
    client = FakeClient(response)

    result = openai_client.request_support_response(
        client,
        model="gpt-4.1-mini",
        system_prompt="system prompt",
        ticket="No puedo entrar",
    )

    assert result == openai_client.OpenAICompletionResult(
        raw_content='{"answer":"ok","confidence":1,"actions":[]}',
        requested_model="gpt-4.1-mini",
        response_model="gpt-4.1-mini-2025-04-14",
        finish_reason="stop",
        prompt_tokens=120,
        cached_prompt_tokens=80,
        completion_tokens=30,
        total_tokens=150,
        latency_ms=250.0,
    )
    assert client.chat.completions.calls == [
        {
            "model": "gpt-4.1-mini",
            "messages": [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "No puedo entrar"},
            ],
            "temperature": 0.0,
            "max_completion_tokens": 250,
        }
    ]


def test_request_support_response_uses_zero_when_prompt_tokens_details_is_absent() -> None:
    response = make_response(
        choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
        usage=make_usage(prompt_tokens_details=ABSENT),
    )
    client = FakeClient(response)

    result = openai_client.request_support_response(
        client,
        model="gpt-4.1-mini",
        system_prompt="system prompt",
        ticket="Consulta",
    )

    assert result.cached_prompt_tokens == 0


def test_request_support_response_uses_zero_when_cached_tokens_is_none() -> None:
    response = make_response(
        choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
        usage=make_usage(
            prompt_tokens_details=make_prompt_tokens_details(cached_tokens=None)
        ),
    )
    client = FakeClient(response)

    result = openai_client.request_support_response(
        client,
        model="gpt-4.1-mini",
        system_prompt="system prompt",
        ticket="Consulta",
    )

    assert result.cached_prompt_tokens == 0


def test_request_support_response_rejects_empty_choices() -> None:
    client = FakeClient(make_response(choices=[]))

    with pytest.raises(
        ValueError, match=re.escape("OpenAI no devolvió ninguna respuesta.")
    ):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )


@pytest.mark.parametrize("content", [None, "", "   ", 123])
def test_request_support_response_rejects_empty_or_invalid_content(
    content: object,
) -> None:
    client = FakeClient(make_response(choices=[make_choice(content)]))

    with pytest.raises(
        ValueError, match=re.escape("OpenAI devolvió una respuesta vacía.")
    ):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )


def test_request_support_response_rejects_missing_usage() -> None:
    client = FakeClient(
        make_response(
            choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
            usage=ABSENT,
        )
    )

    with pytest.raises(
        ValueError,
        match=re.escape("OpenAI no devolvió métricas de uso en la respuesta."),
    ):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )


@pytest.mark.parametrize(
    ("usage", "expected_message"),
    [
        (
            SimpleNamespace(
                completion_tokens=4,
                total_tokens=16,
                prompt_tokens_details=make_prompt_tokens_details(cached_tokens=3),
            ),
            "OpenAI devolvió prompt_tokens inválido.",
        ),
        (
            make_usage(prompt_tokens=True),
            "OpenAI devolvió prompt_tokens inválido.",
        ),
        (
            make_usage(completion_tokens=False),
            "OpenAI devolvió completion_tokens inválido.",
        ),
        (
            make_usage(total_tokens=-1),
            "OpenAI devolvió total_tokens inválido.",
        ),
        (
            make_usage(
                prompt_tokens_details=make_prompt_tokens_details(cached_tokens="3")
            ),
            "OpenAI devolvió cached_prompt_tokens inválido.",
        ),
        (
            make_usage(
                prompt_tokens_details=make_prompt_tokens_details(cached_tokens=True)
            ),
            "OpenAI devolvió cached_prompt_tokens inválido.",
        ),
        (
            make_usage(
                prompt_tokens_details=make_prompt_tokens_details(cached_tokens=-1)
            ),
            "OpenAI devolvió cached_prompt_tokens inválido.",
        ),
    ],
)
def test_request_support_response_rejects_invalid_usage_fields(
    usage: object,
    expected_message: str,
) -> None:
    client = FakeClient(
        make_response(
            choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
            usage=usage,
        )
    )

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )


def test_request_support_response_rejects_cached_tokens_greater_than_prompt_tokens() -> None:
    client = FakeClient(
        make_response(
            choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')],
            usage=make_usage(
                prompt_tokens=2,
                prompt_tokens_details=make_prompt_tokens_details(cached_tokens=3),
            ),
        )
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "OpenAI devolvió cached_prompt_tokens mayor que prompt_tokens."
        ),
    ):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )


@pytest.mark.parametrize(
    ("model", "finish_reason", "expected_message"),
    [
        ("", "stop", "OpenAI devolvió response_model inválido."),
        ("gpt-4.1-mini-2025-04-14", "   ", "OpenAI devolvió finish_reason inválido."),
    ],
)
def test_request_support_response_rejects_invalid_required_metadata(
    model: object,
    finish_reason: object,
    expected_message: str,
) -> None:
    client = FakeClient(
        make_response(
            choices=[
                make_choice(
                    '{"answer":"ok","confidence":1,"actions":[]}',
                    finish_reason=finish_reason,
                )
            ],
            model=model,
        )
    )

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        openai_client.request_support_response(
            client,
            model="gpt-4.1-mini",
            system_prompt="system prompt",
            ticket="Consulta",
        )
