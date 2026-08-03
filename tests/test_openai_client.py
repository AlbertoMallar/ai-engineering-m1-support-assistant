from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from src import openai_client


def make_response(*, choices: list[object]) -> SimpleNamespace:
    return SimpleNamespace(choices=choices)


def make_choice(content: object) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=content))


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


def test_request_support_response_sends_expected_payload() -> None:
    response = make_response(choices=[make_choice('{"answer":"ok","confidence":1,"actions":[]}')])
    client = FakeClient(response)

    raw_content = openai_client.request_support_response(
        client,
        model="gpt-4.1-mini",
        system_prompt="system prompt",
        ticket="No puedo entrar",
    )

    assert raw_content == '{"answer":"ok","confidence":1,"actions":[]}'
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
def test_request_support_response_rejects_empty_content(content: object) -> None:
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
