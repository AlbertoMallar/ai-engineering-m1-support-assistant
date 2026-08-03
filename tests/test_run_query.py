from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from openai import OpenAIError

from src import run_query
from src.metrics import UsageMetrics
from src.openai_client import OpenAICompletionResult


def make_completion_result(
    *,
    raw_content: str = '{"answer":"Probá restablecer tu contraseña.","confidence":0.9,"actions":["Escalar si persiste"]}',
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
        raw_content=raw_content,
        requested_model=requested_model,
        response_model=response_model,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def make_usage_metrics(
    *,
    requested_model: str = "gpt-4.1-mini",
    response_model: str = "gpt-4.1-mini-2025-04-14",
    prompt_variant: str = "few_shot",
    prompt_tokens: int = 120,
    cached_prompt_tokens: int = 80,
    completion_tokens: int = 20,
    total_tokens: int = 140,
    latency_ms: float = 123.46,
    estimated_cost_usd: float = 0.000056,
    finish_reason: str = "stop",
) -> UsageMetrics:
    return UsageMetrics(
        requested_model=requested_model,
        response_model=response_model,
        prompt_variant=prompt_variant,
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        estimated_cost_usd=estimated_cost_usd,
        finish_reason=finish_reason,
    )


def test_parse_args_accepts_multiple_words() -> None:
    args = run_query.parse_args(["No", "puedo", "acceder"])

    assert args.query == ["No", "puedo", "acceder"]
    assert args.prompt_variant == "few_shot"


def test_parse_args_accepts_explicit_few_shot_variant() -> None:
    args = run_query.parse_args(
        ["--prompt-variant", "few_shot", "No", "puedo", "acceder"]
    )

    assert args.prompt_variant == "few_shot"
    assert args.query == ["No", "puedo", "acceder"]


def test_parse_args_accepts_explicit_zero_shot_variant() -> None:
    args = run_query.parse_args(
        ["--prompt-variant", "zero_shot", "No", "puedo", "acceder"]
    )

    assert args.prompt_variant == "zero_shot"
    assert args.query == ["No", "puedo", "acceder"]


def test_parse_args_rejects_unknown_prompt_variant(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        run_query.parse_args(["--prompt-variant", "otro", "Consulta"])

    captured_output = capsys.readouterr()

    assert error.value.code == 2
    assert "--prompt-variant" in captured_output.err
    assert "invalid choice" in captured_output.err


@pytest.mark.parametrize(
    ("prompt_variant", "expected_path"),
    [
        ("few_shot", run_query.PROMPT_PATHS["few_shot"]),
        ("zero_shot", run_query.PROMPT_PATHS["zero_shot"]),
    ],
)
def test_resolve_prompt_path_returns_expected_path(
    prompt_variant: str, expected_path: Path
) -> None:
    assert run_query.resolve_prompt_path(prompt_variant) == expected_path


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
        ("", "gpt-4.1-mini", "Falta OPENAI_API_KEY en el entorno o en .env."),
        ("   ", "gpt-4.1-mini", "Falta OPENAI_API_KEY en el entorno o en .env."),
        ("sk-test", "", "Falta OPENAI_MODEL en el entorno o en .env."),
        ("sk-test", "   ", "Falta OPENAI_MODEL en el entorno o en .env."),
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

    with pytest.raises(ValueError, match=re.escape(expected_message)):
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

    with pytest.raises(
        ValueError,
        match=re.escape(
            "La respuesta del modelo no cumple el contrato: "
            "Field 'answer' must not be empty or whitespace only."
        ),
    ):
        run_query.parse_and_validate_response(raw_content)


def test_build_output_payload_returns_enriched_json_without_mutation() -> None:
    validated_response = {
        "answer": "Probá restablecer tu contraseña.",
        "confidence": 0.9,
        "actions": ["Escalar si persiste"],
    }
    original_response = {
        "answer": validated_response["answer"],
        "confidence": validated_response["confidence"],
        "actions": list(validated_response["actions"]),
    }
    metrics = make_usage_metrics()

    payload = run_query.build_output_payload(validated_response, metrics)

    assert payload == {
        "answer": "Probá restablecer tu contraseña.",
        "confidence": 0.9,
        "actions": ["Escalar si persiste"],
        "metrics": {
            "requested_model": "gpt-4.1-mini",
            "response_model": "gpt-4.1-mini-2025-04-14",
            "prompt_variant": "few_shot",
            "prompt_tokens": 120,
            "cached_prompt_tokens": 80,
            "completion_tokens": 20,
            "total_tokens": 140,
            "latency_ms": 123.46,
            "estimated_cost_usd": 0.000056,
            "finish_reason": "stop",
        },
    }
    assert validated_response == original_response
    assert payload["actions"] is not validated_response["actions"]


@pytest.mark.parametrize(
    ("argv", "expected_prompt_variant", "expected_prompt_path"),
    [
        (
            ["No", "puedo", "entrar"],
            "few_shot",
            run_query.PROMPT_PATHS["few_shot"],
        ),
        (
            ["--prompt-variant", "few_shot", "No", "puedo", "entrar"],
            "few_shot",
            run_query.PROMPT_PATHS["few_shot"],
        ),
        (
            ["--prompt-variant", "zero_shot", "No", "puedo", "entrar"],
            "zero_shot",
            run_query.PROMPT_PATHS["zero_shot"],
        ),
    ],
)
def test_main_returns_zero_prints_json_and_records_csv_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected_prompt_variant: str,
    expected_prompt_path: Path,
) -> None:
    captured: dict[str, object] = {}
    completion_result = make_completion_result()
    usage_metrics = make_usage_metrics(prompt_variant=expected_prompt_variant)
    record_calls: list[dict[str, object]] = []

    def fake_create_openai_client(api_key: str) -> object:
        captured["api_key"] = api_key
        return object()

    def fake_request_support_response(
        client: object,
        *,
        model: str,
        system_prompt: str,
        ticket: str,
    ) -> OpenAICompletionResult:
        captured["client"] = client
        captured["model"] = model
        captured["system_prompt"] = system_prompt
        captured["ticket"] = ticket
        return completion_result

    def fake_build_usage_metrics(
        result: OpenAICompletionResult,
        *,
        prompt_variant: str,
    ) -> UsageMetrics:
        captured["metrics_result"] = result
        captured["prompt_variant"] = prompt_variant
        return usage_metrics

    def fake_load_prompt(prompt_path: Path) -> str:
        captured["prompt_path"] = prompt_path
        return f"prompt {expected_prompt_variant}"

    def fake_append_run_record(
        csv_path: Path,
        *,
        ticket: str,
        validated_response: dict[str, object],
        metrics: UsageMetrics,
    ) -> None:
        record_calls.append(
            {
                "csv_path": csv_path,
                "ticket": ticket,
                "validated_response": validated_response,
                "metrics": metrics,
            }
        )

    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", fake_load_prompt)
    monkeypatch.setattr(run_query, "create_openai_client", fake_create_openai_client)
    monkeypatch.setattr(
        run_query, "request_support_response", fake_request_support_response
    )
    monkeypatch.setattr(run_query, "build_usage_metrics", fake_build_usage_metrics)
    monkeypatch.setattr(run_query, "append_run_record", fake_append_run_record)

    exit_code = run_query.main(argv)
    captured_output = capsys.readouterr()

    assert exit_code == 0
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "gpt-4.1-mini"
    assert captured["prompt_path"] == expected_prompt_path
    assert captured["system_prompt"] == f"prompt {expected_prompt_variant}"
    assert captured["ticket"] == "No puedo entrar"
    assert captured["metrics_result"] == completion_result
    assert captured["prompt_variant"] == expected_prompt_variant
    assert record_calls == [
        {
            "csv_path": run_query.METRICS_CSV_PATH,
            "ticket": "No puedo entrar",
            "validated_response": {
                "answer": "Probá restablecer tu contraseña.",
                "confidence": 0.9,
                "actions": ["Escalar si persiste"],
            },
            "metrics": usage_metrics,
        }
    ]
    assert captured_output.err == ""
    assert captured_output.out == json.dumps(
        {
            "answer": "Probá restablecer tu contraseña.",
            "confidence": 0.9,
            "actions": ["Escalar si persiste"],
            "metrics": {
                "requested_model": "gpt-4.1-mini",
                "response_model": "gpt-4.1-mini-2025-04-14",
                "prompt_variant": expected_prompt_variant,
                "prompt_tokens": 120,
                "cached_prompt_tokens": 80,
                "completion_tokens": 20,
                "total_tokens": 140,
                "latency_ms": 123.46,
                "estimated_cost_usd": 0.000056,
                "finish_reason": "stop",
            },
        },
        ensure_ascii=False,
        indent=2,
    ) + "\n"


def test_main_records_after_validating_contract_and_building_metrics(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events: list[str] = []
    validated_response = {
        "answer": "Probá restablecer tu contraseña.",
        "confidence": 0.9,
        "actions": ["Escalar si persiste"],
    }
    usage_metrics = make_usage_metrics()

    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query, "request_support_response", lambda client, **kwargs: make_completion_result()
    )

    def fake_parse_and_validate_response(raw_content: str) -> dict[str, object]:
        events.append("parse")
        return validated_response

    def fake_build_usage_metrics(
        result: OpenAICompletionResult,
        *,
        prompt_variant: str,
    ) -> UsageMetrics:
        events.append("metrics")
        return usage_metrics

    def fake_append_run_record(
        csv_path: Path,
        *,
        ticket: str,
        validated_response: dict[str, object],
        metrics: UsageMetrics,
    ) -> None:
        events.append("record")

    monkeypatch.setattr(
        run_query, "parse_and_validate_response", fake_parse_and_validate_response
    )
    monkeypatch.setattr(run_query, "build_usage_metrics", fake_build_usage_metrics)
    monkeypatch.setattr(run_query, "append_run_record", fake_append_run_record)

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 0
    assert captured_output.err == ""
    assert events == ["parse", "metrics", "record"]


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
    ) -> OpenAICompletionResult:
        raise OpenAIError("SDK error")

    monkeypatch.setattr(
        run_query, "request_support_response", fake_request_support_response
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert "Error: SDK error" in captured_output.err


def test_main_returns_one_for_model_without_configured_pricing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-unknown"))
    monkeypatch.setattr(
        run_query,
        "load_prompt",
        lambda prompt_path: (_ for _ in ()).throw(AssertionError("No debe cargar el prompt")),
    )
    monkeypatch.setattr(
        run_query,
        "create_openai_client",
        lambda api_key: (_ for _ in ()).throw(AssertionError("No debe crear el cliente")),
    )
    monkeypatch.setattr(
        run_query,
        "request_support_response",
        lambda client, **kwargs: (_ for _ in ()).throw(AssertionError("No debe llamar a OpenAI")),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert (
        captured_output.err
        == "Error: No hay precios configurados para el modelo: gpt-unknown\n"
    )


def test_main_returns_one_for_invalid_json_response_without_recording(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query,
        "request_support_response",
        lambda client, **kwargs: make_completion_result(raw_content="no es json"),
    )
    monkeypatch.setattr(
        run_query,
        "append_run_record",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe registrar si el JSON base es inválido")
        ),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert captured_output.err == "Error: La respuesta del modelo no es JSON válido.\n"


def test_main_returns_one_for_invalid_contract_without_recording(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query,
        "request_support_response",
        lambda client, **kwargs: make_completion_result(
            raw_content='{"answer":"","confidence":0.9,"actions":[]}'
        ),
    )
    monkeypatch.setattr(
        run_query,
        "append_run_record",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe registrar si el contrato base es inválido")
        ),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert "Error: La respuesta del modelo no cumple el contrato:" in captured_output.err


def test_main_returns_one_when_build_usage_metrics_fails_without_recording(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query, "request_support_response", lambda client, **kwargs: make_completion_result()
    )
    monkeypatch.setattr(
        run_query,
        "build_usage_metrics",
        lambda result, **kwargs: (_ for _ in ()).throw(
            ValueError("No se pudieron construir las métricas.")
        ),
    )
    monkeypatch.setattr(
        run_query,
        "append_run_record",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe registrar si fallan las métricas")
        ),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert captured_output.err == "Error: No se pudieron construir las métricas.\n"


def test_main_returns_one_when_csv_write_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query, "request_support_response", lambda client, **kwargs: make_completion_result()
    )
    monkeypatch.setattr(
        run_query,
        "append_run_record",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert (
        captured_output.err
        == "Error: No se pudo guardar el registro CSV: disk full\n"
    )


def test_main_returns_one_when_usage_metrics_are_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_query, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_query, "load_prompt", lambda prompt_path: "prompt principal")
    monkeypatch.setattr(run_query, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_query,
        "request_support_response",
        lambda client, **kwargs: (_ for _ in ()).throw(
            ValueError("OpenAI no devolvió métricas de uso en la respuesta.")
        ),
    )

    exit_code = run_query.main(["Consulta"])
    captured_output = capsys.readouterr()

    assert exit_code == 1
    assert captured_output.out == ""
    assert (
        captured_output.err
        == "Error: OpenAI no devolvió métricas de uso en la respuesta.\n"
    )
