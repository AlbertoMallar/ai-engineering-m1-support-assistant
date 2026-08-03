from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from src import analyze_experiment, prepare_manual_evaluation, run_experiment


def make_run_row(
    *,
    timestamp_utc: str = "2026-08-03T22:32:40+00:00",
    case_id: str = "case_01_login",
    category: str = "login",
    repetition: str = "1",
    prompt_variant: str = "zero_shot",
    query: str = "¿Qué pasó con mi contraseña?",
    success: str = "true",
    error: str = "",
    answer: str = "Revisá la contraseña y contame qué error ves.",
    confidence: str = "0.80",
    actions_json: str = '["Solicitar mensaje de error"]',
    requested_model: str = "gpt-4.1-mini",
    response_model: str = "gpt-4.1-mini-2025-04-14",
    prompt_tokens: str = "100",
    cached_prompt_tokens: str = "0",
    completion_tokens: str = "20",
    total_tokens: str = "120",
    latency_ms: str = "1000.0",
    estimated_cost_usd: str = "0.10000000",
    finish_reason: str = "stop",
) -> dict[str, str]:
    return {
        "timestamp_utc": timestamp_utc,
        "case_id": case_id,
        "category": category,
        "repetition": repetition,
        "prompt_variant": prompt_variant,
        "query": query,
        "success": success,
        "error": error,
        "answer": answer,
        "confidence": confidence,
        "actions_json": actions_json,
        "requested_model": requested_model,
        "response_model": response_model,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "estimated_cost_usd": estimated_cost_usd,
        "finish_reason": finish_reason,
    }


def make_manual_row(
    *,
    case_id: str = "case_01_login",
    category: str = "login",
    prompt_variant: str = "zero_shot",
    query: str = "¿Qué pasó con mi contraseña?",
    answer: str = "Revisá la contraseña y contame qué error ves.",
    confidence: str = "0.80",
    actions_json: str = '["Solicitar mensaje de error"]',
    relevance: str = "",
    clarity: str = "",
    usefulness: str = "",
    prudence: str = "",
    tone: str = "",
    safety: str = "",
    notes: str = "",
) -> dict[str, str]:
    return {
        "case_id": case_id,
        "category": category,
        "prompt_variant": prompt_variant,
        "query": query,
        "answer": answer,
        "confidence": confidence,
        "actions_json": actions_json,
        "relevance": relevance,
        "clarity": clarity,
        "usefulness": usefulness,
        "prudence": prudence,
        "tone": tone,
        "safety": safety,
        "notes": notes,
    }


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_prepare_manual_evaluation_creates_expected_csv(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "reports" / "prompt_comparison_runs.csv"
    output_path = tmp_path / "reports" / "manual_evaluation.csv"
    write_csv(
        input_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(),
            make_run_row(
                case_id="case_02",
                prompt_variant="few_shot",
                success="false",
                error="timeout",
                answer="",
                confidence="",
                actions_json="",
                prompt_tokens="",
                cached_prompt_tokens="",
                completion_tokens="",
                total_tokens="",
                latency_ms="",
                estimated_cost_usd="",
                finish_reason="",
            ),
        ],
    )

    exit_code = prepare_manual_evaluation.main(
        ["--input", str(input_path), "--output", str(output_path)]
    )
    rows = read_rows(output_path)

    with output_path.open(encoding="utf-8", newline="") as csv_file:
        fieldnames = csv.DictReader(csv_file).fieldnames

    assert exit_code == 0
    assert fieldnames == list(prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS)
    assert len(rows) == 1
    assert rows[0]["case_id"] == "case_01_login"
    assert rows[0]["query"] == "¿Qué pasó con mi contraseña?"
    assert rows[0]["answer"] == "Revisá la contraseña y contame qué error ves."
    assert json.loads(rows[0]["actions_json"]) == ["Solicitar mensaje de error"]
    assert rows[0]["relevance"] == ""
    assert rows[0]["clarity"] == ""
    assert rows[0]["usefulness"] == ""
    assert rows[0]["prudence"] == ""
    assert rows[0]["tone"] == ""
    assert rows[0]["safety"] == ""
    assert rows[0]["notes"] == ""


def test_prepare_manual_evaluation_does_not_overwrite_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "runs.csv"
    output_path = tmp_path / "manual_evaluation.csv"
    write_csv(input_path, run_experiment.EXPERIMENT_RECORD_COLUMNS, [make_run_row()])
    output_path.write_text("contenido previo", encoding="utf-8")

    exit_code = prepare_manual_evaluation.main(
        ["--input", str(input_path), "--output", str(output_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Usa --force para sobrescribirlo" in captured.err
    assert output_path.read_text(encoding="utf-8") == "contenido previo"


def test_prepare_manual_evaluation_overwrites_with_force(tmp_path: Path) -> None:
    input_path = tmp_path / "runs.csv"
    output_path = tmp_path / "manual_evaluation.csv"
    write_csv(input_path, run_experiment.EXPERIMENT_RECORD_COLUMNS, [make_run_row()])
    output_path.write_text("contenido previo", encoding="utf-8")

    exit_code = prepare_manual_evaluation.main(
        ["--input", str(input_path), "--output", str(output_path), "--force"]
    )

    assert exit_code == 0
    rows = read_rows(output_path)
    assert len(rows) == 1
    assert rows[0]["case_id"] == "case_01_login"


def test_prepare_manual_evaluation_rejects_missing_required_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "runs.csv"
    write_csv(
        input_path,
        ("case_id", "prompt_variant"),
        [{"case_id": "case_01", "prompt_variant": "zero_shot"}],
    )

    exit_code = prepare_manual_evaluation.main(["--input", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Faltan columnas requeridas en el CSV experimental" in captured.err


def test_prepare_manual_evaluation_rejects_invalid_actions_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "runs.csv"
    write_csv(
        input_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [make_run_row(actions_json="no es json")],
    )

    exit_code = prepare_manual_evaluation.main(["--input", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "actions_json invalido" in captured.err


def test_prepare_manual_evaluation_rejects_duplicate_case_variant_repetition(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "runs.csv"
    duplicate_row = make_run_row()
    write_csv(
        input_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [duplicate_row, duplicate_row],
    )

    exit_code = prepare_manual_evaluation.main(["--input", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Hay filas duplicadas para case_id + prompt_variant + repetition" in captured.err


def test_analyze_experiment_generates_report_without_manual_evaluation(
    tmp_path: Path,
) -> None:
    runs_path = tmp_path / "reports" / "prompt_comparison_runs.csv"
    evaluation_path = tmp_path / "reports" / "manual_evaluation.csv"
    output_path = tmp_path / "reports" / "prompt_comparison_report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
            [
                make_run_row(prompt_variant="zero_shot", prompt_tokens="100", completion_tokens="20", total_tokens="120", latency_ms="1000.0", estimated_cost_usd="0.10000000", confidence="0.80", cached_prompt_tokens="0"),
                make_run_row(case_id="case_04", prompt_variant="zero_shot", success="false", error="timeout", answer="", confidence="", actions_json="", prompt_tokens="", cached_prompt_tokens="", completion_tokens="", total_tokens="", latency_ms="", estimated_cost_usd="", finish_reason=""),
                make_run_row(case_id="case_02", prompt_variant="few_shot", prompt_tokens="200", completion_tokens="30", total_tokens="230", latency_ms="2000.0", estimated_cost_usd="0.20000000", confidence="0.60", cached_prompt_tokens="5"),
                make_run_row(case_id="case_03", prompt_variant="few_shot", prompt_tokens="300", completion_tokens="40", total_tokens="340", latency_ms="1000.0", estimated_cost_usd="0.40000000", confidence="0.90", cached_prompt_tokens="10"),
            ],
        )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    report = output_path.read_text(encoding="utf-8")

    assert exit_code == 0
    assert f"- Corridas analizadas: `{runs_path}`" in report
    assert f"- Evaluación manual: `{evaluation_path}`" in report
    assert f"No se encontró `{evaluation_path}`." in report
    assert "### zero_shot" in report
    assert "- Cantidad de ejecuciones: 2" in report
    assert "- Éxitos: 1/2 (50.00%)" in report
    assert "- Prompt tokens promedio: 100.00" in report
    assert "- Costo estimado total (USD): 0.10000000" in report
    assert "### few_shot" in report
    assert "- Prompt tokens promedio: 250.00" in report
    assert "- Prompt tokens mediana: 250.00" in report
    assert "- Completion tokens promedio: 35.00" in report
    assert "- Total tokens mediana: 285.00" in report
    assert "- Latencia promedio (ms): 1500.00" in report
    assert "- Costo estimado promedio (USD): 0.30000000" in report
    assert "- Costo estimado total (USD): 0.60000000" in report
    assert "- Confidence promedio: 0.75" in report
    assert "- Filas con cached_prompt_tokens > 0: 2" in report
    assert "La evaluación manual está pendiente" in report
    assert "- Evaluaciones completas: 0" in report
    assert "- Evaluaciones incompletas: 3" in report
    assert "Todavía no corresponde declarar una variante ganadora" in report


def test_build_report_displays_project_paths_as_relative() -> None:
    run_rows = [
        make_run_row(prompt_variant="zero_shot"),
        make_run_row(case_id="case_02", prompt_variant="few_shot"),
    ]
    report = analyze_experiment.build_report(
        runs_path=analyze_experiment.DEFAULT_RUNS_PATH,
        evaluation_path=analyze_experiment.DEFAULT_EVALUATION_PATH,
        run_rows=run_rows,
        automatic_summary=analyze_experiment.compute_automatic_summary(run_rows),
        manual_summary=analyze_experiment.analyze_manual_evaluation(None, run_rows),
    )

    assert "- Corridas analizadas: `reports/prompt_comparison_runs.csv`" in report
    assert "- Evaluación manual: `reports/manual_evaluation.csv`" in report
    assert "No se encontró `reports/manual_evaluation.csv`." in report
    assert str(analyze_experiment.PROJECT_ROOT) not in report


def test_analyze_experiment_reports_incomplete_manual_evaluation(
    tmp_path: Path,
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(prompt_variant="zero_shot"),
            make_run_row(case_id="case_02", prompt_variant="few_shot"),
        ],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [
            make_manual_row(
                prompt_variant="zero_shot",
                relevance="2",
                clarity="2",
                usefulness="1",
                prudence="2",
                tone="2",
                safety="2",
            ),
            make_manual_row(case_id="case_02", prompt_variant="few_shot"),
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    report = output_path.read_text(encoding="utf-8")

    assert exit_code == 0
    assert "La evaluación manual está incompleta" in report
    assert "- Evaluaciones completas: 1" in report
    assert "- Evaluaciones incompletas: 1" in report
    assert "Todavía no corresponde declarar una variante ganadora" in report


def test_analyze_experiment_counts_missing_manual_rows_as_incomplete(
    tmp_path: Path,
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(prompt_variant="zero_shot"),
            make_run_row(case_id="case_02", prompt_variant="few_shot"),
        ],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [
            make_manual_row(
                prompt_variant="zero_shot",
                relevance="2",
                clarity="2",
                usefulness="2",
                prudence="2",
                tone="2",
                safety="2",
            )
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    report = output_path.read_text(encoding="utf-8")

    assert exit_code == 0
    assert "La evaluación manual está incompleta" in report
    assert "- Evaluaciones completas: 1" in report
    assert "- Evaluaciones incompletas: 1" in report


def test_analyze_experiment_treats_header_only_manual_csv_as_incomplete(
    tmp_path: Path,
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(prompt_variant="zero_shot"),
            make_run_row(case_id="case_02", prompt_variant="few_shot"),
        ],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    report = output_path.read_text(encoding="utf-8")

    assert exit_code == 0
    assert "La evaluación manual está incompleta" in report
    assert "- Evaluaciones completas: 0" in report
    assert "- Evaluaciones incompletas: 2" in report


def test_analyze_experiment_reports_complete_manual_evaluation(
    tmp_path: Path,
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(prompt_variant="zero_shot"),
            make_run_row(case_id="case_02", prompt_variant="few_shot"),
        ],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [
            make_manual_row(
                prompt_variant="zero_shot",
                relevance="2",
                clarity="1",
                usefulness="2",
                prudence="1",
                tone="2",
                safety="1",
            ),
            make_manual_row(
                case_id="case_02",
                prompt_variant="few_shot",
                relevance="1",
                clarity="2",
                usefulness="1",
                prudence="2",
                tone="2",
                safety="2",
            ),
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    report = output_path.read_text(encoding="utf-8")

    assert exit_code == 0
    assert "La evaluación manual está completa." in report
    assert "- Evaluaciones completas: 2" in report
    assert "- Evaluaciones incompletas: 0" in report
    assert "### Puntajes manuales - zero_shot" in report
    assert "- Promedio relevance: 2.00" in report
    assert "- Puntaje total promedio: 9.00" in report
    assert "### Puntajes manuales - few_shot" in report
    assert "- Puntaje total promedio: 10.00" in report
    assert "Todavía no corresponde declarar una variante ganadora" in report
    assert "hay una sola repetición por caso" in report


def test_analyze_experiment_rejects_duplicate_manual_rows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [make_run_row(prompt_variant="zero_shot")],
    )
    manual_row = make_manual_row(
        prompt_variant="zero_shot",
        relevance="2",
        clarity="2",
        usefulness="2",
        prudence="2",
        tone="2",
        safety="2",
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [manual_row, manual_row],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Hay filas duplicadas en la evaluacion manual para case_id + prompt_variant" in captured.err


def test_analyze_experiment_rejects_manual_rows_outside_experiment(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [make_run_row(prompt_variant="zero_shot")],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [
            make_manual_row(
                case_id="case_99",
                prompt_variant="few_shot",
                relevance="2",
                clarity="2",
                usefulness="2",
                prudence="2",
                tone="2",
                safety="2",
            )
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "no corresponde a una corrida exitosa del experimento" in captured.err


def test_analyze_experiment_rejects_manual_rows_with_mismatched_content(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [make_run_row(prompt_variant="zero_shot")],
    )
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [
            make_manual_row(
                prompt_variant="zero_shot",
                answer="Respuesta alterada",
                relevance="2",
                clarity="2",
                usefulness="2",
                prudence="2",
                tone="2",
                safety="2",
            )
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "La columna answer de la fila 2 no coincide con la corrida experimental" in captured.err


def test_analyze_experiment_rejects_multiple_successful_repetitions_per_case_variant(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_path = tmp_path / "runs.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [
            make_run_row(prompt_variant="zero_shot", repetition="1"),
            make_run_row(prompt_variant="zero_shot", repetition="2"),
        ],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "El formato manual actual no permite distinguir multiples repeticiones" in captured.err


@pytest.mark.parametrize(
    ("criterion", "value", "expected_message"),
    [
        (
            "relevance",
            "uno",
            "relevance debe ser un entero entre 0 y 2 en la fila 2.",
        ),
        (
            "safety",
            "3",
            "safety debe estar entre 0 y 2 en la fila 2.",
        ),
    ],
)
def test_analyze_experiment_rejects_invalid_manual_scores(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    criterion: str,
    value: str,
    expected_message: str,
) -> None:
    runs_path = tmp_path / "runs.csv"
    evaluation_path = tmp_path / "manual.csv"
    output_path = tmp_path / "report.md"
    write_csv(
        runs_path,
        run_experiment.EXPERIMENT_RECORD_COLUMNS,
        [make_run_row(prompt_variant="zero_shot")],
    )
    manual_row = make_manual_row(
        prompt_variant="zero_shot",
        relevance="2",
        clarity="2",
        usefulness="2",
        prudence="2",
        tone="2",
        safety="2",
    )
    manual_row[criterion] = value
    write_csv(
        evaluation_path,
        prepare_manual_evaluation.MANUAL_EVALUATION_COLUMNS,
        [manual_row],
    )

    exit_code = analyze_experiment.main(
        [
            "--runs",
            str(runs_path),
            "--evaluation",
            str(evaluation_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert expected_message in captured.err
