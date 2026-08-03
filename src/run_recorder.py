"""CSV persistence helpers for successful CLI runs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.metrics import UsageMetrics

RUN_RECORD_COLUMNS = (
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


def _resolve_timestamp(timestamp: datetime | None) -> datetime:
    """Return an aware UTC timestamp for the CSV row."""
    if timestamp is None:
        return datetime.now(timezone.utc)

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp debe incluir información de zona horaria.")

    return timestamp.astimezone(timezone.utc)


def append_run_record(
    csv_path: Path,
    *,
    ticket: str,
    validated_response: dict[str, Any],
    metrics: UsageMetrics,
    timestamp: datetime | None = None,
) -> None:
    """Append a successful run to the CSV file, creating it when needed."""
    resolved_timestamp = _resolve_timestamp(timestamp)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row = {
        "timestamp_utc": resolved_timestamp.isoformat(timespec="seconds"),
        "query": ticket,
        "answer": validated_response["answer"],
        "confidence": validated_response["confidence"],
        "actions_json": json.dumps(validated_response["actions"], ensure_ascii=False),
        "prompt_variant": metrics.prompt_variant,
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

    with csv_path.open("a", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=RUN_RECORD_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
