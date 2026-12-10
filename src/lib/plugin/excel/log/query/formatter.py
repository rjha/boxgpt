from __future__ import annotations
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Protocol


class ResultFormatter(Protocol):
    """Interface for formatting a single database row into a JSON-ready dict."""

    def format(
        self,
        row: dict[str, Any],
        include_nulls: bool = False,
    ) -> dict[str, Any]: ...


def _serialize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return round(float(value), 4)
    if isinstance(value, float):
        return round(value, 4)
    return value


class PlantLogFormatter:
    """Formats a single plant_log row into a JSON-serializable dict."""

    def format(
        self,
        row: dict[str, Any],
        include_nulls: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in row.items():
            serialized = _serialize_value(val)
            if serialized is not None or include_nulls:
                out[key] = serialized
        return out