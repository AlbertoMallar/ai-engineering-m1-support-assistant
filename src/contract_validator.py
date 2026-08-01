"""Este módulo protege a la aplicación de respuestas mal formadas. 
Verifica que el resultado tenga exactamente los campos esperados y 
que cada valor use el tipo y rango definidos 
antes de que otros componentes lo procesen."""

from __future__ import annotations

from typing import Any

EXPECTED_FIELDS = {"answer", "confidence", "actions"}


def validate_response_contract(payload: Any) -> None:
    """Validate a parsed Python object against the response contract."""
    if not isinstance(payload, dict):
        raise ValueError("Response payload must be a dictionary.")

    payload_fields = set(payload.keys())
    missing_fields = EXPECTED_FIELDS - payload_fields
    extra_fields = payload_fields - EXPECTED_FIELDS

    if missing_fields or extra_fields:
        error_parts: list[str] = []

        if missing_fields:
            missing_fields_text = ", ".join(sorted(missing_fields))
            error_parts.append(f"Missing required fields: {missing_fields_text}.")

        if extra_fields:
            extra_fields_text = ", ".join(sorted(extra_fields))
            error_parts.append(f"Unexpected fields: {extra_fields_text}.")

        raise ValueError(" ".join(error_parts))

    answer = payload["answer"]
    if not isinstance(answer, str):
        raise ValueError("Field 'answer' must be a string.")
    if not answer.strip():
        raise ValueError("Field 'answer' must not be empty or whitespace only.")

    confidence = payload["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Field 'confidence' must be an int or float.")
    if not 0 <= confidence <= 1:
        raise ValueError("Field 'confidence' must be between 0 and 1 inclusive.")

    actions = payload["actions"]
    if not isinstance(actions, list):
        raise ValueError("Field 'actions' must be a list.")
    if len(actions) > 3:
        raise ValueError("Field 'actions' must contain between 0 and 3 items.")

    for index, action in enumerate(actions):
        if not isinstance(action, str):
            raise ValueError(f"Action at index {index} must be a string.")
        if not action.strip():
            raise ValueError(
                f"Action at index {index} must not be empty or whitespace only."
            )
