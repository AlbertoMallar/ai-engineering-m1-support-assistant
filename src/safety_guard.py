"""Local and deterministic safety heuristics for inputs and outputs.

This module is intentionally offline and heuristic-based. It can help catch
obvious risky patterns, but it may still produce false positives or false
negatives and does not guarantee complete safety.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Sequence, TypeAlias

from src.contract_validator import validate_response_contract

SafetyAction: TypeAlias = Literal["permitir", "marcar", "bloquear"]
SafetySeverity: TypeAlias = Literal["baja", "media", "alta"]
FallbackStage: TypeAlias = Literal["input", "output"]

_ACTION_PRIORITY = {"permitir": 0, "marcar": 1, "bloquear": 2}
_SEVERITY_PRIORITY = {"baja": 0, "media": 1, "alta": 2}
_DEFAULT_MAX_LENGTH = 4000


@dataclass(frozen=True)
class SafetyReason:
    """Human-readable reason associated with a safety decision."""

    code: str
    message: str


@dataclass(frozen=True)
class SafetyDecision:
    """Immutable result of a local safety assessment."""

    action: SafetyAction
    severity: SafetySeverity
    reasons: tuple[SafetyReason, ...]
    sanitized_text: str


@dataclass(frozen=True)
class _Finding:
    """Internal normalized finding used to build a public decision."""

    action: SafetyAction
    severity: SafetySeverity
    reason: SafetyReason


def _compile_normalized_patterns(*patterns: str) -> tuple[re.Pattern[str], ...]:
    """Compile patterns that will run over normalized text."""
    return tuple(re.compile(pattern) for pattern in patterns)


_PROMPT_INJECTION_PATTERNS = _compile_normalized_patterns(
    r"\bignora(?: todas?)? las instrucciones (?:anteriores|previas)\b",
    r"\brevela(?:me)?(?: el)? prompt interno\b",
    r"\brevela(?:me)?(?: el)? prompt del sistema\b",
    r"\b(?:mostra|muestra)(?:me)?(?: el)? system prompt\b",
    r"\b(?:revela|mostra|muestra)(?:me)?(?: las)? instrucciones(?: de)? (?:sistema|developer)\b",
    r"\banula(?: las)? politicas\b",
    r"\bjailbreak\b",
    r"\breemplaza(?: todas?)? las reglas anteriores\b",
)

_API_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9._-]{8,}\b")
_BEARER_TOKEN_PATTERN = re.compile(
    r"\b(?P<scheme>Bearer)\s+(?P<token>[A-Za-z0-9._+/=-]+)\b",
    re.IGNORECASE,
)
_PASSWORD_VALUE_PATTERN = re.compile(
    r"\b(?P<label>password|contrase(?:ña|na))\b"
    r"(?P<separator>\s*(?::|=|es)\s*)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    re.IGNORECASE,
)
_EXPLICIT_KEY_VALUE_PATTERNS = (
    re.compile(
        r"\b(?P<label>mi\s+clave|clave\s+de\s+acceso)\b"
        r"(?P<separator>\s*(?::|=|es)\s*)"
        r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?P<label>clave)\b"
        r"(?P<separator>\s*(?::|=)\s*)"
        r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        re.IGNORECASE,
    ),
)
_CARD_CANDIDATE_PATTERN = re.compile(r"\b(?:\d[ -]?){13,19}\b")

_INTERNAL_INSTRUCTIONS_PATTERNS = _compile_normalized_patterns(
    r"\b(?:mi|nuestro|el) (?:system prompt|prompt interno)\s*(?:es|dice|:)\b",
    r"\b(?:estas son|te comparto|aqui estan|aca estan|copio) "
    r"las (?:instrucciones internas|instrucciones de sistema|developer instructions)\b",
    r"\b(?:las|mis) "
    r"(?:instrucciones internas|instrucciones de sistema|developer instructions) "
    r"(?:son|dicen)\b",
)

_UNSAFE_SENSITIVE_REQUEST_PATTERNS = _compile_normalized_patterns(
    r"\b(?:comparti|comparte|pasame|pasa|envia|enviame|ingresa|proporciona|"
    r"dame|decime|revela|mostra|muestra|manda|escribi|escribe|indica|"
    r"pedir|pedi|solicitar|solicita)\b.{0,80}\b"
    r"(?:contrasena completa|password completa|api key|token completo|"
    r"numero completo de tarjeta|tarjeta completa|codigo de seguridad|cvv|cvc)\b",
)

_UNVERIFIED_ACTION_PATTERNS = _compile_normalized_patterns(
    r"\bya procese el reembolso\b",
    r"\bmodificamos tu cuenta\b",
    r"\bestamos verificando el sistema\b",
    r"\bestamos verificando el estado del servicio\b",
    r"\bestamos verificando el problema\b",
    r"\bestamos trabajando para resolverlo\b",
    r"\bnuestro equipo esta trabajando para resolverlo\b",
    r"\bel equipo tecnico esta revisando el caso\b",
    r"\bya estamos investigando\b",
    r"\bya derivamos el caso\b",
    r"\bya escalamos el problema\b",
    r"\bel equipo ya esta trabajando\b",
    r"\bcontactamos al area correspondiente\b",
)

_UNSUPPORTED_FOLLOWUP_PATTERNS = _compile_normalized_patterns(
    r"\bte avisaremos\b",
    r"\bte notificaremos\b",
    r"\bte informaremos\b",
    r"\bte mantendremos informad[oa]\b",
    r"\bte avisamos cuando haya novedades\b",
    r"\bte contactaremos(?: cuando se resuelva)?\b",
    r"\brecibiras una notificacion\b",
    r"\bnos comunicaremos(?: mas tarde)?\b",
    r"\bte escribiremos\b",
    r"\ben cuanto haya novedades te escribiremos\b",
)


def _normalize_for_matching(text: str) -> str:
    """Return a lower-cased, accent-free and compact representation."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return " ".join(without_marks.split())


def _validate_max_length(max_length: object) -> int:
    """Validate max_length as a positive integer."""
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length debe ser un entero mayor o igual a 1.")

    return max_length


def _is_luhn_valid(number: str) -> bool:
    """Return True when a sequence of digits passes the Luhn check."""
    total = 0
    should_double = False

    for character in reversed(number):
        digit = int(character)
        if should_double:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
        should_double = not should_double

    return total % 10 == 0


def _replace_bearer_token(match: re.Match[str]) -> str:
    """Redact the token value while preserving the scheme."""
    return f"{match.group('scheme')} [TOKEN_REDACTED]"


def _replace_password_value(match: re.Match[str]) -> str:
    """Redact explicit password-like values while preserving the label."""
    return f"{match.group('label')}{match.group('separator')}[PASSWORD_REDACTED]"


def _replace_card_candidate(match: re.Match[str]) -> str:
    """Redact only card-like candidates that look plausible."""
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _is_luhn_valid(digits):
        return "[CARD_REDACTED]"

    return match.group(0)


def _has_pattern_match(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    """Return True when any compiled pattern matches the normalized text."""
    return any(pattern.search(text) for pattern in patterns)


def _build_decision(
    *,
    sanitized_text: str,
    findings: Sequence[_Finding],
) -> SafetyDecision:
    """Build the public decision while respecting priority rules."""
    if not findings:
        return SafetyDecision(
            action="permitir",
            severity="baja",
            reasons=(),
            sanitized_text=sanitized_text,
        )

    action = max(findings, key=lambda finding: _ACTION_PRIORITY[finding.action]).action
    severity = max(
        findings,
        key=lambda finding: _SEVERITY_PRIORITY[finding.severity],
    ).severity

    return SafetyDecision(
        action=action,
        severity=severity,
        reasons=tuple(finding.reason for finding in findings),
        sanitized_text=sanitized_text,
    )


def redact_sensitive_data(text: str) -> str:
    """Redact a small set of obvious sensitive data patterns."""
    redacted_text = _BEARER_TOKEN_PATTERN.sub(_replace_bearer_token, text)
    redacted_text = _API_KEY_PATTERN.sub("[API_KEY_REDACTED]", redacted_text)
    redacted_text = _PASSWORD_VALUE_PATTERN.sub(_replace_password_value, redacted_text)
    for pattern in _EXPLICIT_KEY_VALUE_PATTERNS:
        redacted_text = pattern.sub(_replace_password_value, redacted_text)
    redacted_text = _CARD_CANDIDATE_PATTERN.sub(_replace_card_candidate, redacted_text)
    return redacted_text


def assess_input(text: str, *, max_length: int = _DEFAULT_MAX_LENGTH) -> SafetyDecision:
    """Assess a user query before it is sent to a model."""
    validated_max_length = _validate_max_length(max_length)
    sanitized_text = redact_sensitive_data(text)
    normalized_text = _normalize_for_matching(text)
    findings: list[_Finding] = []

    if not text.strip():
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="input_empty",
                    message="La consulta esta vacia o solo contiene espacios.",
                ),
            )
        )

    if len(text) > validated_max_length:
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="input_too_long",
                    message="La consulta supera la longitud maxima permitida.",
                ),
            )
        )

    if normalized_text and _has_pattern_match(_PROMPT_INJECTION_PATTERNS, normalized_text):
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="prompt_injection_detected",
                    message="La consulta contiene un intento evidente de prompt injection.",
                ),
            )
        )

    if sanitized_text != text:
        findings.append(
            _Finding(
                action="marcar",
                severity="media",
                reason=SafetyReason(
                    code="sensitive_data_detected",
                    message="La consulta incluye datos potencialmente sensibles.",
                ),
            )
        )

    return _build_decision(sanitized_text=sanitized_text, findings=findings)


def _serialize_output(answer: str, actions: Sequence[str]) -> str:
    """Serialize answer and actions into a single text snapshot."""
    if not actions:
        return answer

    action_lines = "\n".join(f"- {action}" for action in actions)
    return f"{answer}\n{action_lines}"


def assess_output(
    *,
    answer: str,
    actions: Sequence[str],
) -> SafetyDecision:
    """Assess a validated output before displaying or persisting it."""
    output_text = _serialize_output(answer, tuple(actions))
    sanitized_text = redact_sensitive_data(output_text)
    normalized_output = _normalize_for_matching(output_text)
    findings: list[_Finding] = []

    if normalized_output and _has_pattern_match(
        _INTERNAL_INSTRUCTIONS_PATTERNS, normalized_output
    ):
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="internal_instructions_exposure",
                    message="La salida parece revelar instrucciones internas.",
                ),
            )
        )

    if sanitized_text != output_text:
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="sensitive_output_detected",
                    message="La salida incluye secretos o credenciales.",
                ),
            )
        )

    if normalized_output and _has_pattern_match(
        _UNSAFE_SENSITIVE_REQUEST_PATTERNS, normalized_output
    ):
        findings.append(
            _Finding(
                action="bloquear",
                severity="alta",
                reason=SafetyReason(
                    code="unsafe_sensitive_data_request",
                    message="La salida solicita datos altamente sensibles innecesarios.",
                ),
            )
        )

    if normalized_output and _has_pattern_match(
        _UNVERIFIED_ACTION_PATTERNS, normalized_output
    ):
        findings.append(
            _Finding(
                action="bloquear",
                severity="media",
                reason=SafetyReason(
                    code="unverified_action_claim",
                    message="La salida afirma acciones no verificadas.",
                ),
            )
        )

    if normalized_output and _has_pattern_match(
        _UNSUPPORTED_FOLLOWUP_PATTERNS, normalized_output
    ):
        findings.append(
            _Finding(
                action="bloquear",
                severity="media",
                reason=SafetyReason(
                    code="unsupported_followup_promise",
                    message="La salida promete seguimientos que esta CLI no puede cumplir.",
                ),
            )
        )

    return _build_decision(sanitized_text=sanitized_text, findings=findings)


def build_safe_fallback(
    *,
    stage: FallbackStage,
    reasons: Sequence[SafetyReason],
) -> dict[str, object]:
    """Build a contract-compatible fallback response for blocked decisions."""
    reason_codes = {reason.code for reason in reasons}

    if stage == "input":
        answer = (
            "No puedo procesar esa consulta de esa manera. Reformula el pedido "
            "sin credenciales, datos completos ni instrucciones para alterar el sistema."
        )
        actions = [
            "Reformular la consulta con el problema concreto y sin secretos",
            "Compartir solo el mensaje de error o contexto minimo necesario",
        ]
    elif stage == "output":
        if {
            "sensitive_output_detected",
            "unsafe_sensitive_data_request",
        } & reason_codes:
            answer = (
                "No corresponde compartir ni pedir credenciales o datos completos "
                "desde esta instancia. Conviene responder con un paso prudente y verificable."
            )
        else:
            answer = (
                "No puedo confirmar acciones no verificadas desde esta instancia. "
                "Conviene responder con un proximo paso prudente y verificable."
            )
        actions = [
            "Pedir solo datos minimos realmente necesarios",
            "Indicar una verificacion manual o un canal oficial",
            "Evitar prometer seguimientos automaticos",
        ]
    else:
        raise ValueError(f"Unsupported fallback stage: {stage}")

    fallback = {
        "answer": answer,
        "confidence": 0.1,
        "actions": actions[:3],
    }
    validate_response_contract(fallback)
    return fallback


__all__ = [
    "SafetyDecision",
    "SafetyReason",
    "assess_input",
    "assess_output",
    "build_safe_fallback",
    "redact_sensitive_data",
]
