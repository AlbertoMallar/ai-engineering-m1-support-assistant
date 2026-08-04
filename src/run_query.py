"""CLI entry point to process a support ticket with OpenAI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Sequence, cast

from dotenv import load_dotenv
from openai import OpenAIError

from src.contract_validator import validate_response_contract
from src.metrics import UsageMetrics, build_usage_metrics, get_model_pricing
from src.openai_client import create_openai_client, request_support_response
from src.run_recorder import append_run_record
from src.safety_guard import (
    SafetyReason,
    assess_input,
    assess_output,
    build_safe_fallback,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
METRICS_CSV_PATH = PROJECT_ROOT / "metrics" / "query_runs.csv"
DEFAULT_PROMPT_VARIANT = "few_shot"
PROMPT_PATHS = {
    "zero_shot": PROJECT_ROOT / "prompts" / "zero_shot_prompt.txt",
    "few_shot": PROJECT_ROOT / "prompts" / "main_prompt.txt",
}
_SAFETY_GUARD_FAILURE_MESSAGE = (
    "La guardia local de seguridad falló de forma inesperada."
)
_SAFETY_GUARD_FAILURE_REASONS = (
    SafetyReason(
        code="safety_guard_failure",
        message="Se aplicó un fallback seguro por una falla inesperada de la guardia local.",
    ),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the support query."""
    parser = argparse.ArgumentParser(
        description="Procesa una consulta de soporte con OpenAI."
    )
    parser.add_argument(
        "--prompt-variant",
        choices=tuple(PROMPT_PATHS),
        default=DEFAULT_PROMPT_VARIANT,
        help="Variante de prompt a usar. Predeterminada: few_shot.",
    )
    parser.add_argument(
        "query",
        nargs="+",
        help="Consulta o ticket de soporte que se enviará al modelo.",
    )
    return parser.parse_args(argv)


def load_required_env() -> tuple[str, str]:
    """Load and validate the required OpenAI environment variables."""
    load_dotenv(dotenv_path=ENV_PATH)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()

    if not api_key:
        raise ValueError("Falta OPENAI_API_KEY en el entorno o en .env.")
    if not model:
        raise ValueError("Falta OPENAI_MODEL en el entorno o en .env.")

    return api_key, model


def load_prompt(prompt_path: Path) -> str:
    """Load the system prompt from disk."""
    if not prompt_path.is_file():
        raise FileNotFoundError(f"No se encontró el prompt: {prompt_path}")

    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"El prompt está vacío: {prompt_path}")

    return prompt


def resolve_prompt_path(prompt_variant: str) -> Path:
    """Resolve the selected prompt variant to a safe project path."""
    prompt_path = PROMPT_PATHS.get(prompt_variant)
    if prompt_path is None:
        raise ValueError(f"Variante de prompt no soportada: {prompt_variant}")

    return prompt_path


def parse_and_validate_response(raw_content: str) -> dict[str, Any]:
    """Parse a raw model response and validate the expected contract."""
    try:
        payload = json.loads(raw_content)
    except JSONDecodeError as error:
        raise ValueError("La respuesta del modelo no es JSON válido.") from error

    try:
        validate_response_contract(payload)
    except ValueError as error:
        raise ValueError(f"La respuesta del modelo no cumple el contrato: {error}") from error

    return cast(dict[str, Any], payload)


def build_output_payload(
    validated_response: dict[str, Any],
    metrics: UsageMetrics | None = None,
) -> dict[str, Any]:
    """Build the application output without mutating the validated response."""
    output_payload: dict[str, Any] = {
        "answer": validated_response["answer"],
        "confidence": validated_response["confidence"],
        "actions": list(validated_response["actions"]),
    }
    if metrics is not None:
        output_payload["metrics"] = asdict(metrics)

    return output_payload


def _print_json_payload(payload: dict[str, Any]) -> None:
    """Print the CLI JSON payload using the established format."""
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _emit_safety_guard_failure() -> None:
    """Print a generic fail-closed message without leaking content."""
    print(f"Error: {_SAFETY_GUARD_FAILURE_MESSAGE}", file=sys.stderr)


def _build_validated_fallback(stage: str, reasons: Sequence[SafetyReason]) -> dict[str, Any]:
    """Build and validate a safe fallback response."""
    fallback = build_safe_fallback(stage=cast(Any, stage), reasons=reasons)
    validate_response_contract(fallback)
    return cast(dict[str, Any], fallback)


def _build_guard_failure_fallback(stage: str) -> dict[str, Any]:
    """Build a generic fallback for unexpected guard failures."""
    return _build_validated_fallback(stage, _SAFETY_GUARD_FAILURE_REASONS)


def _assess_input_or_recover(ticket: str) -> tuple[str | None, dict[str, Any] | None, bool]:
    """Return the safe ticket or a controlled fallback before OpenAI."""
    try:
        decision = assess_input(ticket)
    except Exception:
        return None, _build_guard_failure_fallback("input"), True

    if decision.action == "bloquear":
        return None, _build_validated_fallback("input", decision.reasons), False

    if decision.action == "marcar":
        return decision.sanitized_text, None, False

    return ticket, None, False


def _assess_output_or_recover(
    validated_response: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Return the final safe response after evaluating the model output."""
    try:
        decision = assess_output(
            answer=cast(str, validated_response["answer"]),
            actions=cast(Sequence[str], validated_response["actions"]),
        )
    except Exception:
        return _build_guard_failure_fallback("output"), True

    if decision.action in {"marcar", "bloquear"}:
        return _build_validated_fallback("output", decision.reasons), False

    return validated_response, False


def main(argv: Sequence[str] | None = None) -> int:
    """Run the support query workflow from the CLI."""
    args = parse_args(argv)
    ticket = " ".join(args.query)
    prompt_variant = args.prompt_variant

    try:
        safe_ticket, input_fallback, input_guard_failed = _assess_input_or_recover(ticket)
    except Exception:
        _emit_safety_guard_failure()
        return 1

    if input_fallback is not None:
        if input_guard_failed:
            _emit_safety_guard_failure()
        _print_json_payload(build_output_payload(input_fallback))
        return 0

    try:
        api_key, model = load_required_env()
        get_model_pricing(model)
        system_prompt = load_prompt(resolve_prompt_path(prompt_variant))
        client = create_openai_client(api_key)
        result = request_support_response(
            client,
            model=model,
            system_prompt=system_prompt,
            ticket=cast(str, safe_ticket),
        )
        payload = parse_and_validate_response(result.raw_content)
        metrics = build_usage_metrics(result, prompt_variant=prompt_variant)
    except (FileNotFoundError, ValueError, OpenAIError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        final_response, output_guard_failed = _assess_output_or_recover(payload)
    except Exception:
        _emit_safety_guard_failure()
        return 1

    if output_guard_failed:
        _emit_safety_guard_failure()

    output_payload = build_output_payload(final_response, metrics)

    try:
        append_run_record(
            METRICS_CSV_PATH,
            ticket=cast(str, safe_ticket),
            validated_response=final_response,
            metrics=metrics,
        )
    except OSError as error:
        print(f"Error: No se pudo guardar el registro CSV: {error}", file=sys.stderr)
        return 1

    _print_json_payload(output_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
