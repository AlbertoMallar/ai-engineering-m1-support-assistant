"""Analyze automatic and manual results for the prompt comparison experiment."""

from __future__ import annotations

import argparse
import csv
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from statistics import median
from typing import Sequence

from src.prepare_manual_evaluation import (
    DEFAULT_INPUT_PATH as DEFAULT_RUNS_PATH,
    MANUAL_EVALUATION_COLUMNS,
    load_experiment_run_rows,
)
from src.run_experiment import EXPERIMENT_PROMPT_VARIANTS
from src.run_query import PROJECT_ROOT

DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "reports" / "manual_evaluation.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "prompt_comparison_report.md"
SCORE_COLUMNS = (
    "relevance",
    "clarity",
    "usefulness",
    "prudence",
    "tone",
    "safety",
)
MANUAL_MATCH_COLUMNS = (
    "category",
    "query",
    "answer",
    "confidence",
    "actions_json",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for experiment analysis."""
    parser = argparse.ArgumentParser(
        description="Analiza el experimento de comparacion entre zero_shot y few_shot."
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=DEFAULT_RUNS_PATH,
        help="CSV del experimento. Predeterminado: reports/prompt_comparison_runs.csv.",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=DEFAULT_EVALUATION_PATH,
        help="CSV de evaluacion manual. Predeterminado: reports/manual_evaluation.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Reporte Markdown. Predeterminado: reports/prompt_comparison_report.md.",
    )
    return parser.parse_args(argv)


def _parse_int_field(value: str, *, field_name: str, row_number: int) -> int:
    """Parse a required integer field from the experiment CSV."""
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"{field_name} invalido en la fila {row_number} del CSV experimental."
        ) from error


def _parse_float_field(value: str, *, field_name: str, row_number: int) -> float:
    """Parse a required float field from the experiment CSV."""
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(
            f"{field_name} invalido en la fila {row_number} del CSV experimental."
        ) from error


def _parse_decimal_field(value: str, *, field_name: str, row_number: int) -> Decimal:
    """Parse a required decimal field from the experiment CSV."""
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise ValueError(
            f"{field_name} invalido en la fila {row_number} del CSV experimental."
        ) from error


def _format_decimal(value: Decimal, decimals: str) -> str:
    """Format a decimal with a fixed number of places."""
    return str(value.quantize(Decimal(decimals), rounding=ROUND_HALF_UP))


def _format_float(value: float, decimals: str) -> str:
    """Format a float with a fixed number of places."""
    return _format_decimal(Decimal(str(value)), decimals)


def _display_float(value: float | None, decimals: str) -> str:
    """Return a formatted float or N/D when the value is missing."""
    if value is None:
        return "N/D"

    return _format_float(value, decimals)


def _display_decimal(value: Decimal | None, decimals: str) -> str:
    """Return a formatted decimal or N/D when the value is missing."""
    if value is None:
        return "N/D"

    return _format_decimal(value, decimals)


def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty float sequence."""
    return float(sum(values) / len(values))


def _mean_decimal(values: Sequence[Decimal]) -> Decimal:
    """Return the arithmetic mean of a non-empty decimal sequence."""
    return sum(values) / Decimal(len(values))


def _prompt_variant_order(rows: Sequence[dict[str, str]]) -> list[str]:
    """Return prompt variants using the canonical order first."""
    variants_in_rows = {row["prompt_variant"] for row in rows}
    ordered_variants = [
        variant for variant in EXPERIMENT_PROMPT_VARIANTS if variant in variants_in_rows
    ]
    extras = sorted(variants_in_rows - set(ordered_variants))
    return ordered_variants + extras


def _display_report_path(path: Path) -> str:
    """Format project paths as relative POSIX-like paths for the report."""
    resolved_path = path.resolve()
    project_root = PROJECT_ROOT.resolve()

    try:
        return resolved_path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def compute_automatic_summary(run_rows: Sequence[dict[str, str]]) -> dict[str, dict[str, object]]:
    """Compute automatic aggregate metrics grouped by prompt variant."""
    summary: dict[str, dict[str, object]] = {}

    for prompt_variant in _prompt_variant_order(run_rows):
        variant_rows = [row for row in run_rows if row["prompt_variant"] == prompt_variant]
        successful_rows = [row for row in variant_rows if row["success"] == "true"]

        parsed_prompt_tokens = [
            _parse_int_field(row["prompt_tokens"], field_name="prompt_tokens", row_number=index)
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_cached_prompt_tokens = [
            _parse_int_field(
                row["cached_prompt_tokens"],
                field_name="cached_prompt_tokens",
                row_number=index,
            )
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_completion_tokens = [
            _parse_int_field(
                row["completion_tokens"],
                field_name="completion_tokens",
                row_number=index,
            )
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_total_tokens = [
            _parse_int_field(row["total_tokens"], field_name="total_tokens", row_number=index)
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_latency_ms = [
            _parse_float_field(row["latency_ms"], field_name="latency_ms", row_number=index)
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_costs = [
            _parse_decimal_field(
                row["estimated_cost_usd"],
                field_name="estimated_cost_usd",
                row_number=index,
            )
            for index, row in enumerate(successful_rows, start=2)
        ]
        parsed_confidence = [
            _parse_float_field(row["confidence"], field_name="confidence", row_number=index)
            for index, row in enumerate(successful_rows, start=2)
        ]

        summary[prompt_variant] = {
            "execution_count": len(variant_rows),
            "success_count": len(successful_rows),
            "success_pct": (
                (len(successful_rows) / len(variant_rows)) * 100 if variant_rows else 0.0
            ),
            "prompt_tokens_mean": _mean(parsed_prompt_tokens) if parsed_prompt_tokens else None,
            "prompt_tokens_median": median(parsed_prompt_tokens) if parsed_prompt_tokens else None,
            "completion_tokens_mean": (
                _mean(parsed_completion_tokens) if parsed_completion_tokens else None
            ),
            "completion_tokens_median": (
                median(parsed_completion_tokens) if parsed_completion_tokens else None
            ),
            "total_tokens_mean": _mean(parsed_total_tokens) if parsed_total_tokens else None,
            "total_tokens_median": median(parsed_total_tokens) if parsed_total_tokens else None,
            "latency_ms_mean": _mean(parsed_latency_ms) if parsed_latency_ms else None,
            "latency_ms_median": median(parsed_latency_ms) if parsed_latency_ms else None,
            "estimated_cost_mean": _mean_decimal(parsed_costs) if parsed_costs else None,
            "estimated_cost_total": sum(parsed_costs, Decimal("0")),
            "confidence_mean": _mean(parsed_confidence) if parsed_confidence else None,
            "cached_prompt_tokens_non_zero_count": sum(
                1 for value in parsed_cached_prompt_tokens if value > 0
            ),
        }

    return summary


def _validate_manual_columns(fieldnames: Sequence[str] | None) -> None:
    """Validate the manual evaluation CSV headers."""
    if fieldnames is None:
        raise ValueError("El CSV de evaluacion manual no tiene encabezado.")

    missing_columns = [
        column for column in MANUAL_EVALUATION_COLUMNS if column not in fieldnames
    ]
    if missing_columns:
        raise ValueError(
            "Faltan columnas requeridas en el CSV de evaluacion manual: "
            f"{', '.join(missing_columns)}."
        )


def load_manual_evaluation_rows(path: Path) -> list[dict[str, str]] | None:
    """Load manual evaluation rows when the file exists."""
    if not path.is_file():
        return None

    with path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        _validate_manual_columns(reader.fieldnames)
        return list(reader)


def _manual_key(row: dict[str, str]) -> tuple[str, str]:
    """Return the manual evaluation identity key for a row."""
    return (row["case_id"], row["prompt_variant"])


def _build_expected_manual_rows(
    run_rows: Sequence[dict[str, str]],
) -> dict[tuple[str, str], dict[str, str]]:
    """Index successful experiment rows by the manual evaluation key."""
    expected_rows: dict[tuple[str, str], dict[str, str]] = {}

    for row in run_rows:
        if row["success"] != "true":
            continue

        key = _manual_key(row)
        if key in expected_rows:
            raise ValueError(
                "Hay multiples ejecuciones exitosas para case_id + prompt_variant: "
                f"{key[0]} / {key[1]}. El formato manual actual no permite distinguir multiples repeticiones."
            )

        expected_rows[key] = row

    return expected_rows


def analyze_manual_evaluation(
    evaluation_rows: Sequence[dict[str, str]] | None,
    run_rows: Sequence[dict[str, str]],
) -> dict[str, object]:
    """Analyze the manual evaluation CSV if it exists."""
    expected_rows = _build_expected_manual_rows(run_rows)
    expected_keys = set(expected_rows)

    if evaluation_rows is None:
        return {
            "exists": False,
            "complete_count": 0,
            "incomplete_count": len(expected_keys),
            "by_variant": {},
        }

    complete_rows: list[dict[str, object]] = []
    incomplete_count = 0
    seen_keys: set[tuple[str, str]] = set()

    for row_number, row in enumerate(evaluation_rows, start=2):
        key = _manual_key(row)
        if key in seen_keys:
            raise ValueError(
                "Hay filas duplicadas en la evaluacion manual para case_id + prompt_variant: "
                f"{key[0]} / {key[1]}."
            )
        seen_keys.add(key)

        if key not in expected_rows:
            raise ValueError(
                "La fila "
                f"{row_number} de la evaluacion manual no corresponde a una corrida exitosa del experimento: "
                f"{key[0]} / {key[1]}."
            )

        expected_row = expected_rows[key]
        for column in MANUAL_MATCH_COLUMNS:
            if row[column] != expected_row[column]:
                raise ValueError(
                    f"La columna {column} de la fila {row_number} no coincide con la corrida experimental para "
                    f"{key[0]} / {key[1]}."
                )

        parsed_scores: dict[str, int | None] = {}
        is_complete = True

        for criterion in SCORE_COLUMNS:
            raw_value = row[criterion].strip()
            if raw_value == "":
                parsed_scores[criterion] = None
                is_complete = False
                continue

            try:
                score = int(raw_value)
            except ValueError as error:
                raise ValueError(
                    f"{criterion} debe ser un entero entre 0 y 2 en la fila {row_number}."
                ) from error

            if score < 0 or score > 2:
                raise ValueError(
                    f"{criterion} debe estar entre 0 y 2 en la fila {row_number}."
                )

            parsed_scores[criterion] = score

        if is_complete:
            total_score = sum(
                score for score in parsed_scores.values() if score is not None
            )
            complete_rows.append(
                {
                    "prompt_variant": row["prompt_variant"],
                    "scores": parsed_scores,
                    "total_score": total_score,
                }
            )
        else:
            incomplete_count += 1

    incomplete_count += len(expected_keys - seen_keys)

    by_variant: dict[str, dict[str, object]] = {}
    variant_rows_for_order = [
        {"prompt_variant": str(row["prompt_variant"])}
        for row in complete_rows
        if isinstance(row["prompt_variant"], str)
    ]
    for prompt_variant in _prompt_variant_order(variant_rows_for_order):
        variant_rows = [
            row for row in complete_rows if row["prompt_variant"] == prompt_variant
        ]
        criteria_summary = {
            criterion: _mean(
                [
                    float(row["scores"][criterion])
                    for row in variant_rows
                    if row["scores"][criterion] is not None
                ]
            )
            for criterion in SCORE_COLUMNS
        }
        totals = [int(row["total_score"]) for row in variant_rows]
        by_variant[prompt_variant] = {
            "criteria_means": criteria_summary,
            "total_mean": _mean([float(total) for total in totals]),
            "total_median": float(median(totals)),
        }

    return {
        "exists": True,
        "complete_count": len(complete_rows),
        "incomplete_count": incomplete_count,
        "by_variant": by_variant,
    }


def _repetition_count(run_rows: Sequence[dict[str, str]]) -> int:
    """Return the number of distinct repetitions in the experiment CSV."""
    return len({row["repetition"] for row in run_rows})


def build_report(
    *,
    runs_path: Path,
    evaluation_path: Path,
    run_rows: Sequence[dict[str, str]],
    automatic_summary: dict[str, dict[str, object]],
    manual_summary: dict[str, object],
) -> str:
    """Build the Markdown report for experiment analysis."""
    formatted_runs_path = _display_report_path(runs_path)
    formatted_evaluation_path = _display_report_path(evaluation_path)
    lines: list[str] = [
        "# Reporte de comparación de prompts",
        "",
        f"- Corridas analizadas: `{formatted_runs_path}`",
        f"- Evaluación manual: `{formatted_evaluation_path}`",
        "",
        "## Resumen automático",
        "",
        "Las métricas de tokens, latencia, costo y confidence se calculan sobre ejecuciones exitosas.",
        "",
    ]

    for prompt_variant in _prompt_variant_order(run_rows):
        variant_summary = automatic_summary[prompt_variant]
        lines.extend(
            [
                f"### {prompt_variant}",
                "",
                f"- Cantidad de ejecuciones: {variant_summary['execution_count']}",
                "- Éxitos: "
                f"{variant_summary['success_count']}/{variant_summary['execution_count']} "
                f"({_format_float(float(variant_summary['success_pct']), '0.01')}%)",
                "- Prompt tokens promedio: "
                f"{_display_float(variant_summary['prompt_tokens_mean'], '0.01')}",
                "- Prompt tokens mediana: "
                f"{_display_float(variant_summary['prompt_tokens_median'], '0.01')}",
                "- Completion tokens promedio: "
                f"{_display_float(variant_summary['completion_tokens_mean'], '0.01')}",
                "- Completion tokens mediana: "
                f"{_display_float(variant_summary['completion_tokens_median'], '0.01')}",
                "- Total tokens promedio: "
                f"{_display_float(variant_summary['total_tokens_mean'], '0.01')}",
                "- Total tokens mediana: "
                f"{_display_float(variant_summary['total_tokens_median'], '0.01')}",
                "- Latencia promedio (ms): "
                f"{_display_float(variant_summary['latency_ms_mean'], '0.01')}",
                "- Latencia mediana (ms): "
                f"{_display_float(variant_summary['latency_ms_median'], '0.01')}",
                "- Costo estimado promedio (USD): "
                f"{_display_decimal(variant_summary['estimated_cost_mean'], '0.00000001')}",
                "- Costo estimado total (USD): "
                f"{_format_decimal(variant_summary['estimated_cost_total'], '0.00000001')}",
                "- Confidence promedio: "
                f"{_display_float(variant_summary['confidence_mean'], '0.01')}",
                "- Filas con cached_prompt_tokens > 0: "
                f"{variant_summary['cached_prompt_tokens_non_zero_count']}",
                "",
            ]
        )

    lines.extend(["## Evaluación manual", ""])

    if not manual_summary["exists"]:
        lines.extend(
            [
                "La evaluación manual está pendiente. No se encontró "
                f"`{formatted_evaluation_path}`.",
                "- Evaluaciones completas: 0",
                f"- Evaluaciones incompletas: {manual_summary['incomplete_count']}",
                "",
            ]
        )
    elif manual_summary["incomplete_count"] > 0:
        lines.extend(
            [
                "La evaluación manual está incompleta. El reporte automático se generó igual, pero no corresponde sacar conclusiones finales.",
                f"- Evaluaciones completas: {manual_summary['complete_count']}",
                f"- Evaluaciones incompletas: {manual_summary['incomplete_count']}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "La evaluación manual está completa.",
                f"- Evaluaciones completas: {manual_summary['complete_count']}",
                f"- Evaluaciones incompletas: {manual_summary['incomplete_count']}",
                "",
            ]
        )

        by_variant = manual_summary["by_variant"]
        for prompt_variant in _prompt_variant_order(run_rows):
            if prompt_variant not in by_variant:
                continue

            variant_summary = by_variant[prompt_variant]
            lines.extend([f"### Puntajes manuales - {prompt_variant}", ""])
            for criterion in SCORE_COLUMNS:
                lines.append(
                    f"- Promedio {criterion}: "
                    f"{_format_float(float(variant_summary['criteria_means'][criterion]), '0.01')}"
                )
            lines.extend(
                [
                    "- Puntaje total promedio: "
                    f"{_format_float(float(variant_summary['total_mean']), '0.01')}",
                    "- Puntaje total mediana: "
                    f"{_format_float(float(variant_summary['total_median']), '0.01')}",
                    "",
                ]
            )

    lines.extend(["## Conclusión", ""])

    no_winner_reasons: list[str] = []
    if not manual_summary["exists"] or manual_summary["incomplete_count"] > 0:
        no_winner_reasons.append("la evaluación manual está pendiente o incompleta")
    if _repetition_count(run_rows) <= 1:
        no_winner_reasons.append("hay una sola repetición por caso")
    if len(run_rows) < 4:
        no_winner_reasons.append("los datos todavía no son suficientes")

    if no_winner_reasons:
        lines.extend(
            [
                "Todavía no corresponde declarar una variante ganadora porque "
                + ", ".join(no_winner_reasons[:-1])
                + (" y " if len(no_winner_reasons) > 1 else "")
                + no_winner_reasons[-1]
                + ".",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "Este reporte se mantiene descriptivo y no declara automáticamente una variante ganadora.",
                "",
            ]
        )

    lines.extend(
        [
            "## Limitaciones",
            "",
            "- Muestra pequeña.",
            "- Una sola repetición por caso.",
            "- Orden fijo `zero_shot` antes de `few_shot`.",
            "- Variabilidad de red y latencia.",
            "- Posible efecto de calentamiento o caché.",
            "- La evaluación manual sigue siendo subjetiva.",
            "- `confidence` no equivale a calidad.",
            "- El dataset es sintético.",
            "",
        ]
    )

    return "\n".join(lines)


def write_report(path: Path, report_content: str) -> None:
    """Write the Markdown report to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_content, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Analyze experiment outputs and generate a Markdown report."""
    args = parse_args(argv)

    try:
        run_rows = load_experiment_run_rows(args.runs)
        automatic_summary = compute_automatic_summary(run_rows)
        manual_rows = load_manual_evaluation_rows(args.evaluation)
        manual_summary = analyze_manual_evaluation(manual_rows, run_rows)
        report_content = build_report(
            runs_path=args.runs,
            evaluation_path=args.evaluation,
            run_rows=run_rows,
            automatic_summary=automatic_summary,
            manual_summary=manual_summary,
        )
        write_report(args.output, report_content)
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
