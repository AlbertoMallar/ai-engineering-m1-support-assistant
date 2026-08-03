"""Prepare a blank CSV for manual evaluation of experiment responses."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from src.run_experiment import DEFAULT_OUTPUT_PATH as DEFAULT_RUNS_PATH
from src.run_experiment import EXPERIMENT_RECORD_COLUMNS
from src.run_query import PROJECT_ROOT

DEFAULT_INPUT_PATH = DEFAULT_RUNS_PATH
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "manual_evaluation.csv"
MANUAL_EVALUATION_COLUMNS = (
    "case_id",
    "category",
    "prompt_variant",
    "query",
    "answer",
    "confidence",
    "actions_json",
    "relevance",
    "clarity",
    "usefulness",
    "prudence",
    "tone",
    "safety",
    "notes",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for manual evaluation preparation."""
    parser = argparse.ArgumentParser(
        description="Prepara un CSV vacio para la evaluacion manual del experimento."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="CSV del experimento. Predeterminado: reports/prompt_comparison_runs.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV de evaluacion manual. Predeterminado: reports/manual_evaluation.csv.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe el archivo de salida si ya existe.",
    )
    return parser.parse_args(argv)


def _validate_columns(fieldnames: Sequence[str] | None) -> None:
    """Validate that the experiment CSV contains the required columns."""
    if fieldnames is None:
        raise ValueError("El CSV experimental no tiene encabezado.")

    missing_columns = [
        column for column in EXPERIMENT_RECORD_COLUMNS if column not in fieldnames
    ]
    if missing_columns:
        raise ValueError(
            "Faltan columnas requeridas en el CSV experimental: "
            f"{', '.join(missing_columns)}."
        )


def load_experiment_run_rows(path: Path) -> list[dict[str, str]]:
    """Load and validate experiment runs from CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontro el CSV experimental: {path}")

    with path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        _validate_columns(reader.fieldnames)
        rows = list(reader)

    seen_keys: set[tuple[str, str, str]] = set()
    successful_rows = 0

    for row_number, row in enumerate(rows, start=2):
        success = row["success"].strip()
        if success not in {"true", "false"}:
            raise ValueError(
                f"success debe ser true o false en la fila {row_number}."
            )

        duplicate_key = (
            row["case_id"],
            row["prompt_variant"],
            row["repetition"],
        )
        if duplicate_key in seen_keys:
            raise ValueError(
                "Hay filas duplicadas para case_id + prompt_variant + repetition: "
                f"{duplicate_key[0]} / {duplicate_key[1]} / {duplicate_key[2]}."
            )
        seen_keys.add(duplicate_key)

        if success == "true":
            successful_rows += 1
            try:
                json.loads(row["actions_json"])
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"actions_json invalido en la fila {row_number}."
                ) from error

    if successful_rows == 0:
        raise ValueError("El CSV experimental no contiene filas exitosas.")

    return rows


def build_manual_evaluation_rows(run_rows: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Build blank manual evaluation rows from successful experiment runs."""
    evaluation_rows: list[dict[str, str]] = []

    for row in run_rows:
        if row["success"] != "true":
            continue

        evaluation_rows.append(
            {
                "case_id": row["case_id"],
                "category": row["category"],
                "prompt_variant": row["prompt_variant"],
                "query": row["query"],
                "answer": row["answer"],
                "confidence": row["confidence"],
                "actions_json": row["actions_json"],
                "relevance": "",
                "clarity": "",
                "usefulness": "",
                "prudence": "",
                "tone": "",
                "safety": "",
                "notes": "",
            }
        )

    return evaluation_rows


def write_manual_evaluation_csv(
    output_path: Path,
    rows: Sequence[dict[str, str]],
    *,
    force: bool,
) -> None:
    """Write the manual evaluation CSV to disk."""
    if output_path.exists() and not force:
        raise FileExistsError(
            f"El archivo de evaluacion manual ya existe: {output_path}. Usa --force para sobrescribirlo."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANUAL_EVALUATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare the blank CSV used for manual evaluation."""
    args = parse_args(argv)

    try:
        run_rows = load_experiment_run_rows(args.input)
        evaluation_rows = build_manual_evaluation_rows(run_rows)
        write_manual_evaluation_csv(args.output, evaluation_rows, force=args.force)
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
