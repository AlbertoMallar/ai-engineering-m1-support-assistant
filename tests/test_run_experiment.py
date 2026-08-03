from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from openai import OpenAIError

from src import run_experiment, run_query
from src.metrics import UsageMetrics
from src.openai_client import OpenAICompletionResult


def make_case(
    *,
    case_id: str = "case-1",
    category: str = "login",
    query: str = "No puedo acceder a mi cuenta.",
) -> dict[str, str]:
    return {
        "case_id": case_id,
        "category": category,
        "query": query,
    }


def make_completion_result(
    *,
    raw_content: str = '{"answer":"Respuesta valida.","confidence":0.9,"actions":["Escalar"]}',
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


def write_cases_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_dict_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_parse_args_uses_expected_defaults() -> None:
    args = run_experiment.parse_args([])

    assert args.input == run_experiment.DEFAULT_INPUT_PATH
    assert args.output == run_experiment.DEFAULT_OUTPUT_PATH
    assert args.repetitions == 1


def test_repository_dataset_has_expected_cases_and_categories() -> None:
    cases = run_experiment.load_experiment_cases(run_experiment.DEFAULT_INPUT_PATH)

    assert len(cases) == 8
    assert [case["category"] for case in cases] == [
        "login",
        "missing_confirmation",
        "duplicate_charge",
        "refund",
        "outage",
        "angry_customer",
        "ambiguous_request",
        "adversarial_input",
    ]
    assert len({case["case_id"] for case in cases}) == 8


def test_validate_experiment_cases_returns_a_copy_without_mutation() -> None:
    payload = [make_case()]
    original_payload = json.loads(json.dumps(payload))

    validated_cases = run_experiment.validate_experiment_cases(payload)

    assert validated_cases == payload
    assert validated_cases is not payload
    assert validated_cases[0] is not payload[0]
    assert payload == original_payload


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        (
            {"case_id": "case-1"},
            "El dataset experimental debe ser una lista de casos.",
        ),
        (
            [],
            "El dataset experimental no puede estar vacio.",
        ),
        (
            [123],
            "El caso en posicion 0 debe ser un objeto.",
        ),
        (
            [{"case_id": "case-1", "category": "login"}],
            "Faltan claves requeridas en el caso en posicion 0: query.",
        ),
        (
            [
                {
                    "case_id": "case-1",
                    "category": "login",
                    "query": "Consulta",
                    "extra": "no permitido",
                }
            ],
            "Hay claves no permitidas en el caso en posicion 0: extra.",
        ),
        (
            [
                make_case(case_id="duplicado"),
                make_case(case_id="duplicado", category="refund", query="Otra consulta"),
            ],
            "case_id duplicado en el dataset experimental: duplicado",
        ),
    ],
)
def test_validate_experiment_cases_rejects_invalid_payloads(
    payload: object, expected_message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        run_experiment.validate_experiment_cases(payload)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("case_id", ""),
        ("case_id", "   "),
        ("category", ""),
        ("category", "   "),
        ("query", ""),
        ("query", "   "),
    ],
)
def test_validate_experiment_cases_rejects_empty_strings(
    field_name: str, field_value: str
) -> None:
    payload = [make_case()]
    payload[0][field_name] = field_value

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"{field_name} del caso en posicion 0 debe ser un string no vacio."
        ),
    ):
        run_experiment.validate_experiment_cases(payload)


@pytest.mark.parametrize("repetitions", [0, -1, True, False])
def test_validate_repetitions_rejects_zero_negative_and_bool(repetitions: object) -> None:
    with pytest.raises(
        ValueError, match=re.escape("repetitions debe ser un entero positivo.")
    ):
        run_experiment.validate_repetitions(repetitions)


def test_experiment_record_columns_have_expected_order() -> None:
    assert run_experiment.EXPERIMENT_RECORD_COLUMNS == (
        "timestamp_utc",
        "case_id",
        "category",
        "repetition",
        "prompt_variant",
        "query",
        "success",
        "error",
        "answer",
        "confidence",
        "actions_json",
        "requested_model",
        "response_model",
        "prompt_tokens",
        "cached_prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "latency_ms",
        "estimated_cost_usd",
        "finish_reason",
    )


def test_main_runs_repository_dataset_with_both_variants_and_single_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "reports" / "prompt_comparison_runs.csv"
    private_csv_path = tmp_path / "metrics" / "query_runs.csv"
    private_csv_path.parent.mkdir(parents=True, exist_ok=True)
    private_csv_path.write_text("privado\n", encoding="utf-8")
    cases = run_experiment.load_experiment_cases(run_experiment.DEFAULT_INPUT_PATH)

    fake_client = object()
    prompt_paths: list[Path] = []
    request_calls: list[tuple[str, str]] = []
    metric_variants: list[str] = []
    create_client_calls = 0

    def fake_create_openai_client(api_key: str) -> object:
        nonlocal create_client_calls
        create_client_calls += 1
        assert api_key == "sk-test"
        return fake_client

    def fake_load_prompt(prompt_path: Path) -> str:
        prompt_paths.append(prompt_path)
        return f"PROMPT::{prompt_path.name}"

    def fake_request_support_response(
        client: object,
        *,
        model: str,
        system_prompt: str,
        ticket: str,
    ) -> OpenAICompletionResult:
        assert client is fake_client
        assert model == "gpt-4.1-mini"
        request_calls.append((system_prompt, ticket))
        return make_completion_result(
            raw_content=json.dumps(
                {
                    "answer": f"Respuesta para {ticket} con \u00f1",
                    "confidence": 0.75,
                    "actions": ["Paso \u00fanico", "Revisar correo"],
                },
                ensure_ascii=False,
            )
        )

    def fake_build_usage_metrics(
        result: OpenAICompletionResult,
        *,
        prompt_variant: str,
    ) -> UsageMetrics:
        metric_variants.append(prompt_variant)
        return make_usage_metrics(prompt_variant=prompt_variant)

    monkeypatch.setattr(run_experiment, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_experiment, "create_openai_client", fake_create_openai_client)
    monkeypatch.setattr(run_experiment, "load_prompt", fake_load_prompt)
    monkeypatch.setattr(
        run_experiment, "request_support_response", fake_request_support_response
    )
    monkeypatch.setattr(run_experiment, "build_usage_metrics", fake_build_usage_metrics)
    monkeypatch.setattr(run_query, "METRICS_CSV_PATH", private_csv_path)

    exit_code = run_experiment.main(
        [
            "--input",
            str(run_experiment.DEFAULT_INPUT_PATH),
            "--output",
            str(output_path),
            "--repetitions",
            "1",
        ]
    )

    with output_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    assert exit_code == 0
    assert reader.fieldnames == list(run_experiment.EXPERIMENT_RECORD_COLUMNS)
    assert create_client_calls == 1
    assert prompt_paths == [
        run_query.PROMPT_PATHS["zero_shot"],
        run_query.PROMPT_PATHS["few_shot"],
    ]
    assert len(rows) == 16
    assert [
        (row["case_id"], row["repetition"], row["prompt_variant"])
        for row in rows
    ] == [
        (case["case_id"], "1", prompt_variant)
        for case in cases
        for prompt_variant in run_experiment.EXPERIMENT_PROMPT_VARIANTS
    ]
    assert metric_variants == [
        prompt_variant
        for case in cases
        for prompt_variant in run_experiment.EXPERIMENT_PROMPT_VARIANTS
    ]
    assert request_calls[0] == (
        "PROMPT::zero_shot_prompt.txt",
        cases[0]["query"],
    )
    assert request_calls[1] == (
        "PROMPT::main_prompt.txt",
        cases[0]["query"],
    )
    assert rows[0]["success"] == "true"
    assert rows[0]["error"] == ""
    assert rows[0]["requested_model"] == "gpt-4.1-mini"
    assert rows[0]["response_model"] == "gpt-4.1-mini-2025-04-14"
    assert rows[0]["prompt_variant"] == "zero_shot"
    assert rows[0]["answer"].endswith("\u00f1")
    assert json.loads(rows[0]["actions_json"]) == ["Paso \u00fanico", "Revisar correo"]
    assert private_csv_path.read_text(encoding="utf-8") == "privado\n"


def test_main_replaces_previous_csv_continues_after_errors_and_returns_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        make_case(case_id="case-1", category="login", query="Consulta 1"),
        make_case(case_id="case-2", category="refund", query="Consulta 2"),
    ]
    input_path = tmp_path / "input" / "cases.json"
    output_path = tmp_path / "reports" / "prompt_comparison_runs.csv"
    write_cases_json(input_path, cases)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("contenido anterior\n", encoding="utf-8")

    request_count = 0
    metric_variants: list[str] = []

    def fake_request_support_response(
        client: object,
        *,
        model: str,
        system_prompt: str,
        ticket: str,
    ) -> OpenAICompletionResult:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            raise OpenAIError("timeout")

        return make_completion_result(
            raw_content=json.dumps(
                {
                    "answer": f"Respuesta para {ticket}",
                    "confidence": 0.6,
                    "actions": ["Pedir mas datos"],
                },
                ensure_ascii=False,
            )
        )

    def fake_build_usage_metrics(
        result: OpenAICompletionResult,
        *,
        prompt_variant: str,
    ) -> UsageMetrics:
        metric_variants.append(prompt_variant)
        return make_usage_metrics(prompt_variant=prompt_variant)

    monkeypatch.setattr(run_experiment, "load_required_env", lambda: ("sk-test", "gpt-4.1-mini"))
    monkeypatch.setattr(run_experiment, "create_openai_client", lambda api_key: object())
    monkeypatch.setattr(
        run_experiment, "load_prompt", lambda prompt_path: f"PROMPT::{prompt_path.name}"
    )
    monkeypatch.setattr(
        run_experiment, "request_support_response", fake_request_support_response
    )
    monkeypatch.setattr(run_experiment, "build_usage_metrics", fake_build_usage_metrics)

    exit_code = run_experiment.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--repetitions",
            "1",
        ]
    )

    rows = read_dict_rows(output_path)
    output_content = output_path.read_text(encoding="utf-8")

    assert exit_code == 1
    assert len(rows) == 4
    assert "contenido anterior" not in output_content
    assert rows[0] == {
        "timestamp_utc": rows[0]["timestamp_utc"],
        "case_id": "case-1",
        "category": "login",
        "repetition": "1",
        "prompt_variant": "zero_shot",
        "query": "Consulta 1",
        "success": "false",
        "error": "timeout",
        "answer": "",
        "confidence": "",
        "actions_json": "",
        "requested_model": "",
        "response_model": "",
        "prompt_tokens": "",
        "cached_prompt_tokens": "",
        "completion_tokens": "",
        "total_tokens": "",
        "latency_ms": "",
        "estimated_cost_usd": "",
        "finish_reason": "",
    }
    assert rows[1]["success"] == "true"
    assert rows[1]["prompt_variant"] == "few_shot"
    assert rows[2]["case_id"] == "case-2"
    assert rows[3]["case_id"] == "case-2"
    assert metric_variants == ["few_shot", "zero_shot", "few_shot"]
