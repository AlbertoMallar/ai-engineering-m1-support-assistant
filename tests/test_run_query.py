from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from openai import OpenAIError

from src import run_query


def test_parse_args_accepts_multiple_words() -> None:
    args = run_query.parse_args(["No", "puedo", "acceder"])

    assert args.query == ["No", "puedo", "acceder"]


def test_load_required_env_returns_values(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Path] = {}

    def fake_load_dotenv(*, dotenv_path: Path) -> None:
        captured["dotenv_path"] = dotenv_path

    monkeypatch.setattr(run_query, "load_dotenv", fake_load_dotenv)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")

    api_key, model = run_query.load_required_env()

    assert api_key == "sk-test"
    assert model == "gpt-4.1-mini"
    assert captured["dotenv_path"] == run_query.ENV_PATH


@pytest.mark.parametrize(
    ("api_key", "model", "expected_message"),
    [
        ("", "gpt-4.1-mini", "Falta OPENAI_API_KEY"),
        ("   ", "gpt-4.1-mini", "Falta OPENAI_API_KEY"),
        ("sk-test", "", "Falta OPENAI_MODEL"),
        ("sk-test", "   ", "Falta OPENAI_MODEL"),
    ],
)
def test_load_required_env_rejects_missing_values(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
    model: str,
    expected_message: str,
) -> None:
    monkeypatch.setattr(run_query, "load_dotenv", lambda *, dotenv_path: None)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setenv("OPENAI_MODEL", model)

    with pytest.raises(ValueError, match=expected_message):
        run_query.load_required_env()


def test_load_required_env_rejects_missing_api_key_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_query, "load_dotenv", lambda *, dotenv_path: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")

    with pytest.raises(
        ValueError, match=re.escape("Falta OPENAI_API_KEY en el entorno o en .env.")
    ):
        run_query.load_required_env()


def test_load_prompt_returns_content(tmp_path: Path) -> None:
    prompt_path = tmp_path / "main_prompt.txt"
    prompt_path.write_text("Prompt válido", encoding="utf-8")

    prompt = run_query.load_prompt(prompt_path)

    assert prompt == "Prompt válido"


def test_load_prompt_rejects_missing_file(tmp_path: Path) -> None:
    prompt_path = tmp_path / "missing_prompt.txt"

    with pytest.raises(FileNotFoundError, match="No se encontró el prompt"):
        run_query.load_prompt(prompt_path)


def test_load_prompt_rejects_empty_file(tmp_path: Path) -> None:
    prompt_path = tmp_path / "empty_prompt.txt"
    prompt_path.write_text("   \n", encoding="utf-8")

    with pytest.raises(ValueError, match="El prompt está vacío"):
        run_query.load_prompt(prompt_path)


def test_parse_and_validate_response_returns_dict() -> None:
    raw_content = '{"answer":"Probá restablecer tu contraseña.","confidence":0.9,"actions":["Escalar si persiste"]}'

    payload = run_query.parse_and_validate_response(raw_content)

    assert payload == {
        "answer": "Probá restablecer tu contraseña.",
        "confidence": 0.9,
        "actions": ["Escalar si persiste"],
    }


def test_parse_and_validate_response_rejects_invalid_json() -> None:
    with pytest.raises(
        ValueError, match=re.escape("La respuesta del modelo no es JSON válido.")
    ):
        run_query.parse_and_validate_response('{"answer": ')


def test_parse_and_validate_response_rejects_invalid_contract() -> None:
    raw_content = '{"answer":"","confidence":0.5,"actions":[]}'

    with pytest.raises(ValueError, match="La respuesta del modelo no cumple el contrato:"):
        run_query.parse_and_validate_response(raw_content)


def test_main_returns_zero_and_prints_valid_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def fake_create_openai_client(api_key: str) -> object:
        captured["api_key"] = api_key
        return object()

    def fake_request_support_response(
        client: object,
        *,
        model: str,
        system_prompt: str,
        ticket: str,
    ) -> str:
        captured["client"] = client
        captured["model"] = model
        captured["system_prompt"] = system_prompt
        captured["ticket"] = ticket
        return '{"answer":"Probá restablecer tu contraseña.","confidence":0.9,"actions":["Escalar si persiste"]}'

    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", fake_create_openai_client)
    monkeypatch.setattr(
        run_query, "request_support_response", fake_request_support_response
    )

    exit_code = run_query.main(["No", "puedo", "entrar"])
    captured_output = capsys.readouterr()

    assert exit_code == 0
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "gpt-4.1-mini"
    assert captured["system_prompt"] == "prompt principal"
    assert captured["ticket"] == "No puedo entrar"
    assert captured_output.err == ""
    assert captured_output.out == json.dumps(
        {
            "answer": "Probá restablecer tu contraseña.",
            "confidence": 0.9,
            "actions": ["Escalar si persiste"],
        },
        ensure_ascii=False,
        indent=2,
    ) + "\n"


def test_main_returns_one_for_empty_query(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run_query.main(["   "])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert "Error: La consulta no puede estar vacía." in captured_output.err


def test_main_returns_one_for_openai_sdk_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())

    def fake_request_support_response(
        client: object,
        *,
        model: str,
        system_prompt: str,
        ticket: str,
    ) -> str:
        raise OpenAIError("SDK error")

    monkeypatch.setattr(
        run_query, "request_support_response", fake_request_support_response
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert "Error: SDK error" in captured_output.err


def test_main_returns_one_for_invalid_json_response(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query, "request_support_response", lambda client, **kwargs: "no es json"
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert (
        captured_output.err
        == "Error: La respuesta del modelo no es JSON válido.\n"
    )
