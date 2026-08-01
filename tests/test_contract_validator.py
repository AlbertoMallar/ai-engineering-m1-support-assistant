"""comprueba automáticamente que validate_response_contract() 
respete todas las reglas acordadas."""

from __future__ import annotations

import re
from copy import deepcopy

import pytest

from src.contract_validator import validate_response_contract


def test_validate_response_contract_accepts_valid_response_with_actions() -> None:
    payload = {
        "answer": "Tu solicitud fue derivada al equipo de facturación.",
        "confidence": 0.85,
        "actions": ["Revisar la factura", "Responderle al cliente"],
    }
    original_payload = deepcopy(payload)

    result = validate_response_contract(payload)

    assert result is None
    assert payload == original_payload


def test_validate_response_contract_accepts_empty_actions() -> None:
    payload = {
        "answer": "No hace falta realizar acciones adicionales.",
        "confidence": 0,
        "actions": [],
    }

    result = validate_response_contract(payload)

    assert result is None


def test_validate_response_contract_accepts_three_actions() -> None:
    payload = {
        "answer": "Seguimos con el circuito estándar de soporte.",
        "confidence": 1,
        "actions": ["Crear ticket", "Asignar prioridad", "Avisar al cliente"],
    }

    result = validate_response_contract(payload)

    assert result is None


@pytest.mark.parametrize(
    ("payload", "error_message"),
    [
        (["not", "a", "dict"], "Response payload must be a dictionary."),
        (
            {"answer": "Respuesta", "confidence": 0.5},
            "Missing required fields: actions.",
        ),
        (
            {
                "answer": "Respuesta",
                "confidence": 0.5,
                "actions": [],
                "category": "billing",
            },
            "Unexpected fields: category.",
        ),
        ({"answer": "Respuesta", "category": "billing"}, "Missing required fields:"),
    ],
)
def test_validate_response_contract_rejects_invalid_root_or_fields(
    payload: object, error_message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(error_message)):
        validate_response_contract(payload)


@pytest.mark.parametrize(
    ("payload", "error_message"),
    [
        (
            {"answer": 123, "confidence": 0.5, "actions": []},
            "Field 'answer' must be a string.",
        ),
        (
            {"answer": "", "confidence": 0.5, "actions": []},
            "Field 'answer' must not be empty or whitespace only.",
        ),
        (
            {"answer": "   ", "confidence": 0.5, "actions": []},
            "Field 'answer' must not be empty or whitespace only.",
        ),
    ],
)
def test_validate_response_contract_rejects_invalid_answer(
    payload: dict[str, object], error_message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(error_message)):
        validate_response_contract(payload)


@pytest.mark.parametrize(
    ("payload", "error_message"),
    [
        (
            {"answer": "Respuesta", "confidence": "0.5", "actions": []},
            "Field 'confidence' must be an int or float.",
        ),
        (
            {"answer": "Respuesta", "confidence": True, "actions": []},
            "Field 'confidence' must be an int or float.",
        ),
        (
            {"answer": "Respuesta", "confidence": False, "actions": []},
            "Field 'confidence' must be an int or float.",
        ),
        (
            {"answer": "Respuesta", "confidence": -0.01, "actions": []},
            "Field 'confidence' must be between 0 and 1 inclusive.",
        ),
        (
            {"answer": "Respuesta", "confidence": 1.01, "actions": []},
            "Field 'confidence' must be between 0 and 1 inclusive.",
        ),
    ],
)
def test_validate_response_contract_rejects_invalid_confidence(
    payload: dict[str, object], error_message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(error_message)):
        validate_response_contract(payload)


@pytest.mark.parametrize(
    ("payload", "error_message"),
    [
        (
            {"answer": "Respuesta", "confidence": 0.5, "actions": "Crear ticket"},
            "Field 'actions' must be a list.",
        ),
        (
            {
                "answer": "Respuesta",
                "confidence": 0.5,
                "actions": ["Uno", "Dos", "Tres", "Cuatro"],
            },
            "Field 'actions' must contain between 0 and 3 items.",
        ),
        (
            {"answer": "Respuesta", "confidence": 0.5, "actions": ["Uno", 2]},
            "Action at index 1 must be a string.",
        ),
        (
            {"answer": "Respuesta", "confidence": 0.5, "actions": [""]},
            "Action at index 0 must not be empty or whitespace only.",
        ),
        (
            {"answer": "Respuesta", "confidence": 0.5, "actions": ["   "]},
            "Action at index 0 must not be empty or whitespace only.",
        ),
    ],
)
def test_validate_response_contract_rejects_invalid_actions(
    payload: dict[str, object], error_message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(error_message)):
        validate_response_contract(payload)
