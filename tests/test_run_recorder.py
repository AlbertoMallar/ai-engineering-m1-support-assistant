from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src import run_recorder
from src.metrics import UsageMetrics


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


def make_validated_response() -> dict[str, object]:
    return {
        "answer": "Probá restablecer tu contraseña.",
        "confidence": 0.9,
        "actions": ["Escalar si persiste", "Solicitar captura"],
    }


def read_dict_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_append_run_record_creates_parent_directory_file_header_and_row(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "nested" / "metrics" / "query_runs.csv"
    validated_response = make_validated_response()
    metrics = make_usage_metrics()
    timestamp = datetime(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc)

    run_recorder.append_run_record(
        csv_path,
        ticket="No puedo entrar",
        validated_response=validated_response,
        metrics=metrics,
        timestamp=timestamp,
    )

    assert csv_path.is_file()
    rows = read_dict_rows(csv_path)

    assert rows == [
        {
            "timestamp_utc": "2026-08-03T19:15:30+00:00",
            "query": "No puedo entrar",
            "answer": "Probá restablecer tu contraseña.",
            "confidence": "0.9",
            "actions_json": '["Escalar si persiste", "Solicitar captura"]',
            "prompt_variant": "few_shot",
            "requested_model": "gpt-4.1-mini",
            "response_model": "gpt-4.1-mini-2025-04-14",
            "prompt_tokens": "120",
            "cached_prompt_tokens": "80",
            "completion_tokens": "20",
            "total_tokens": "140",
            "latency_ms": "123.46",
            "estimated_cost_usd": "5.6e-05",
            "finish_reason": "stop",
        }
    ]


def test_append_run_record_writes_single_header_for_multiple_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "query_runs.csv"

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta 1",
        validated_response=make_validated_response(),
        metrics=make_usage_metrics(),
        timestamp=datetime(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc),
    )
    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta 2",
        validated_response=make_validated_response(),
        metrics=make_usage_metrics(),
        timestamp=datetime(2026, 8, 3, 19, 16, 30, tzinfo=timezone.utc),
    )

    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.reader(csv_file))

    assert rows[0] == list(run_recorder.RUN_RECORD_COLUMNS)
    assert len(rows) == 3
    assert rows[1][1] == "Consulta 1"
    assert rows[2][1] == "Consulta 2"


def test_append_run_record_writes_header_when_file_exists_but_is_empty(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "query_runs.csv"
    csv_path.write_text("", encoding="utf-8")

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta",
        validated_response=make_validated_response(),
        metrics=make_usage_metrics(),
        timestamp=datetime(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc),
    )

    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.reader(csv_file))

    assert rows[0] == list(run_recorder.RUN_RECORD_COLUMNS)
    assert len(rows) == 2


def test_append_run_record_preserves_unicode_commas_and_newlines(tmp_path: Path) -> None:
    csv_path = tmp_path / "query_runs.csv"
    validated_response = {
        "answer": "Línea 1,\nLínea 2 con tilde y emoji básico: ñ",
        "confidence": 0.75,
        "actions": ["Pedir número de orden, si existe", "Revisar envío\ninterno"],
    }

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta con coma,\ny salto de línea",
        validated_response=validated_response,
        metrics=make_usage_metrics(),
        timestamp=datetime(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc),
    )

    rows = read_dict_rows(csv_path)

    assert rows[0]["query"] == "Consulta con coma,\ny salto de línea"
    assert rows[0]["answer"] == "Línea 1,\nLínea 2 con tilde y emoji básico: ñ"
    assert json.loads(rows[0]["actions_json"]) == [
        "Pedir número de orden, si existe",
        "Revisar envío\ninterno",
    ]


def test_append_run_record_uses_current_utc_when_timestamp_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "query_runs.csv"

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: timezone | None = None) -> datetime:
            assert tz is timezone.utc
            return cls(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc)

    monkeypatch.setattr(run_recorder, "datetime", FrozenDateTime)

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta",
        validated_response=make_validated_response(),
        metrics=make_usage_metrics(),
    )

    rows = read_dict_rows(csv_path)

    assert rows[0]["timestamp_utc"] == "2026-08-03T19:15:30+00:00"


def test_append_run_record_converts_aware_timestamps_to_utc(tmp_path: Path) -> None:
    csv_path = tmp_path / "query_runs.csv"
    timestamp = datetime(
        2026, 8, 3, 16, 15, 30, tzinfo=timezone(timedelta(hours=-3))
    )

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta",
        validated_response=make_validated_response(),
        metrics=make_usage_metrics(),
        timestamp=timestamp,
    )

    rows = read_dict_rows(csv_path)

    assert rows[0]["timestamp_utc"] == "2026-08-03T19:15:30+00:00"


def test_append_run_record_rejects_naive_datetime(tmp_path: Path) -> None:
    csv_path = tmp_path / "query_runs.csv"

    with pytest.raises(
        ValueError,
        match=re.escape("timestamp debe incluir información de zona horaria."),
    ):
        run_recorder.append_run_record(
            csv_path,
            ticket="Consulta",
            validated_response=make_validated_response(),
            metrics=make_usage_metrics(),
            timestamp=datetime(2026, 8, 3, 19, 15, 30),
        )


def test_append_run_record_does_not_mutate_validated_response(tmp_path: Path) -> None:
    csv_path = tmp_path / "query_runs.csv"
    validated_response = make_validated_response()
    original_response = {
        "answer": validated_response["answer"],
        "confidence": validated_response["confidence"],
        "actions": list(validated_response["actions"]),
    }
    metrics = make_usage_metrics()

    run_recorder.append_run_record(
        csv_path,
        ticket="Consulta",
        validated_response=validated_response,
        metrics=metrics,
        timestamp=datetime(2026, 8, 3, 19, 15, 30, tzinfo=timezone.utc),
    )

    assert validated_response == original_response
    assert validated_response["actions"] == original_response["actions"]
    assert metrics == make_usage_metrics()


def test_run_record_columns_have_the_expected_order() -> None:
    assert run_recorder.RUN_RECORD_COLUMNS == (
        "timestamp_utc",
        "query",
        "answer",
        "confidence",
        "actions_json",
        "prompt_variant",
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
