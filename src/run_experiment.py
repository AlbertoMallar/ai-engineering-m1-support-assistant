"""Experimental runner to compare prompt variants on synthetic cases."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Mapping, Sequence

from openai import OpenAI, OpenAIError

from src.metrics import UsageMetrics, build_usage_metrics, get_model_pricing
from src.openai_client import create_openai_client, request_support_response
from src.run_query import (
    PROJECT_ROOT,
    load_prompt,
    load_required_env,
    parse_and_validate_response,
    resolve_prompt_path,
)

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "experiment_cases.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "prompt_comparison_runs.csv"
EXPERIMENT_PROMPT_VARIANTS = ("zero_shot", "few_shot")
EXPERIMENT_CASE_KEYS = ("case_id", "category", "query")
EXPERIMENT_RECORD_COLUMNS = (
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the prompt comparison experiment."""
    parser = argparse.ArgumentParser(
        description="Ejecuta un experimento reproducible para comparar prompts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Dataset JSON sintetico. Predeterminado: data/experiment_cases.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV experimental. Predeterminado: reports/prompt_comparison_runs.csv.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Cantidad de repeticiones por caso. Predeterminado: 1.",
    )
    return parser.parse_args(argv)


def validate_repetitions(repetitions: object) -> int:
    """Validate repetitions as a positive integer."""
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions debe ser un entero positivo.")

    return repetitions


def _validate_case_string(value: object, *, field_name: str, case_index: int) -> str:
    """Validate a required string field for a dataset case."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{field_name} del caso en posicion {case_index} debe ser un string no vacio."
        )

    return value


def validate_experiment_cases(payload: object) -> list[dict[str, str]]:
    """Validate the experimental dataset and return a normalized copy."""
    if not isinstance(payload, list):
        raise ValueError("El dataset experimental debe ser una lista de casos.")
    if not payload:
        raise ValueError("El dataset experimental no puede estar vacio.")

    normalized_cases: list[dict[str, str]] = []
    seen_case_ids: set[str] = set()
    expected_keys = set(EXPERIMENT_CASE_KEYS)

    for case_index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"El caso en posicion {case_index} debe ser un objeto.")

        missing_keys = [
            key for key in EXPERIMENT_CASE_KEYS if key not in item
        ]
        if missing_keys:
            raise ValueError(
                "Faltan claves requeridas en el caso en posicion "
                f"{case_index}: {', '.join(missing_keys)}."
            )

        additional_keys = sorted(set(item) - expected_keys)
        if additional_keys:
            raise ValueError(
                "Hay claves no permitidas en el caso en posicion "
                f"{case_index}: {', '.join(additional_keys)}."
            )

        case_id = _validate_case_string(
            item["case_id"], field_name="case_id", case_index=case_index
        )
        if case_id in seen_case_ids:
            raise ValueError(f"case_id duplicado en el dataset experimental: {case_id}")

        category = _validate_case_string(
            item["category"], field_name="category", case_index=case_index
        )
        query = _validate_case_string(
            item["query"], field_name="query", case_index=case_index
        )

        seen_case_ids.add(case_id)
        normalized_cases.append(
            {
                "case_id": case_id,
                "category": category,
                "query": query,
            }
        )

    return normalized_cases


def load_experiment_cases(path: Path) -> list[dict[str, str]]:
    """Load and validate the experimental dataset from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontro el dataset experimental: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except JSONDecodeError as error:
        raise ValueError("El dataset experimental no es JSON valido.") from error

    return validate_experiment_cases(payload)


def _resolve_timestamp_iso(timestamp: datetime | None = None) -> str:
    """Return an ISO 8601 UTC timestamp with second precision."""
    if timestamp is None:
        resolved_timestamp = datetime.now(timezone.utc)
    else:
        resolved_timestamp = timestamp.astimezone(timezone.utc)

    return resolved_timestamp.isoformat(timespec="seconds")


def _build_success_row(
    *,
    case: Mapping[str, str],
    repetition: int,
    prompt_variant: str,
    validated_response: dict[str, Any],
    metrics: UsageMetrics,
    timestamp_utc: str,
) -> dict[str, object]:
    """Build a CSV row for a successful experiment execution."""
    return {
        "timestamp_utc": timestamp_utc,
        "case_id": case["case_id"],
        "category": case["category"],
        "repetition": repetition,
        "prompt_variant": prompt_variant,
        "query": case["query"],
        "success": "true",
        "error": "",
        "answer": validated_response["answer"],
        "confidence": validated_response["confidence"],
        "actions_json": json.dumps(validated_response["actions"], ensure_ascii=False),
        "requested_model": metrics.requested_model,
        "response_model": metrics.response_model,
        "prompt_tokens": metrics.prompt_tokens,
        "cached_prompt_tokens": metrics.cached_prompt_tokens,
        "completion_tokens": metrics.completion_tokens,
        "total_tokens": metrics.total_tokens,
        "latency_ms": metrics.latency_ms,
        "estimated_cost_usd": metrics.estimated_cost_usd,
        "finish_reason": metrics.finish_reason,
    }


def _build_failure_row(
    *,
    case: Mapping[str, str],
    repetition: int,
    prompt_variant: str,
    error_message: str,
    timestamp_utc: str,
) -> dict[str, object]:
    """Build a CSV row for a failed experiment execution."""
    return {
        "timestamp_utc": timestamp_utc,
        "case_id": case["case_id"],
        "category": case["category"],
        "repetition": repetition,
        "prompt_variant": prompt_variant,
        "query": case["query"],
        "success": "false",
        "error": error_message,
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


def run_experiment(
    cases: Sequence[dict[str, str]],
    *,
    client: OpenAI,
    model: str,
    prompt_texts: Mapping[str, str],
    output_path: Path,
    repetitions: int,
) -> bool:
    """Run the prompt comparison experiment and persist its CSV rows."""
    repetitions = validate_repetitions(repetitions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    had_failures = False

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EXPERIMENT_RECORD_COLUMNS)
        writer.writeheader()

        for repetition in range(1, repetitions + 1):
            for case in cases:
                for prompt_variant in EXPERIMENT_PROMPT_VARIANTS:
                    timestamp_utc = _resolve_timestamp_iso()

                    try:
                        result = request_support_response(
                            client,
                            model=model,
                            system_prompt=prompt_texts[prompt_variant],
                            ticket=case["query"],
                        )
                        validated_response = parse_and_validate_response(result.raw_content)
                        metrics = build_usage_metrics(
                            result, prompt_variant=prompt_variant
                        )
                        row = _build_success_row(
                            case=case,
                            repetition=repetition,
                            prompt_variant=prompt_variant,
                            validated_response=validated_response,
                            metrics=metrics,
                            timestamp_utc=timestamp_utc,
                        )
                    except (ValueError, OpenAIError) as error:
                        had_failures = True
                        row = _build_failure_row(
                            case=case,
                            repetition=repetition,
                            prompt_variant=prompt_variant,
                            error_message=str(error),
                            timestamp_utc=timestamp_utc,
                        )

                    writer.writerow(row)

    return had_failures


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experimental prompt comparison workflow from the CLI."""
    args = parse_args(argv)

    try:
        cases = load_experiment_cases(args.input)
        repetitions = validate_repetitions(args.repetitions)
        api_key, model = load_required_env()
        get_model_pricing(model)
        prompt_texts = {
            prompt_variant: load_prompt(resolve_prompt_path(prompt_variant))
            for prompt_variant in EXPERIMENT_PROMPT_VARIANTS
        }
        client = create_openai_client(api_key)
        had_failures = run_experiment(
            cases,
            client=client,
            model=model,
            prompt_texts=prompt_texts,
            output_path=args.output,
            repetitions=repetitions,
        )
    except (FileNotFoundError, ValueError, OSError, OpenAIError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 1 if had_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
