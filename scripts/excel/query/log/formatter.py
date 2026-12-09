import json
from pathlib import Path
from typing import Any, Protocol


class ResultFormatter(Protocol):
    """Interface for formatting query result rows into dicts."""

    def format(
        self,
        rows: list[dict[str, Any]],
        query_type: str = "rows",
        include_nulls: bool = False,
    ) -> list[dict[str, Any]]:
        """Format raw database rows into a list of dicts."""
        ...


def _load_catalog_fields(catalog_path: Path) -> list[dict[str, Any]]:
    """Load ordered field definitions from catalog.json."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    fields = catalog.get("fields", [])
    if not isinstance(fields, list):
        raise ValueError("catalog.json 'fields' must be a list.")
    return fields


def _format_cell_value(value: Any, field_meta: dict[str, Any]) -> Any:
    """Apply lightweight type/unit formatting driven by catalog metadata."""
    if value is None:
        return None
    field_type = field_meta.get("type")
    unit = field_meta.get("unit")

    if field_type == "float" and isinstance(value, (int, float, str)):
        try:
            num = round(float(value), 4)
            return f"{num} {unit}" if unit else num
        except ValueError:
            return value

    if unit and isinstance(value, (int, float)):
        return f"{value} {unit}"

    return value


class KeyValueFormatter:
    """Formats rows from a JSONB key-value table (meta_data / fields) using catalog.json."""

    def __init__(self, catalog_path: Path, containers: tuple[str, ...] = ("fields", "meta_data")) -> None:
        self.catalog_path = catalog_path
        self.containers = containers
        self.catalog_fields = _load_catalog_fields(catalog_path)

    def _extract_field_value(self, row: dict[str, Any], field_meta: dict[str, Any]) -> Any:
        field_name = field_meta["name"]
        preferred = field_meta.get("container")

        if preferred and isinstance(row.get(preferred), dict) and field_name in row[preferred]:
            return row[preferred][field_name]
        if field_name in row:
            return row[field_name]
        for container in self.containers:
            if isinstance(row.get(container), dict) and field_name in row[container]:
                return row[container][field_name]
        return None

    def _format_single_row(
        self,
        row: dict[str, Any],
        include_nulls: bool,
    ) -> dict[str, Any]:
        formatted: dict[str, Any] = {}
        for field_meta in self.catalog_fields:
            name = field_meta["name"]
            raw_val = self._extract_field_value(row, field_meta)
            val = _format_cell_value(raw_val, field_meta)
            if val is not None or include_nulls:
                formatted[name] = val
        return formatted

    def format(
        self,
        rows: list[dict[str, Any]],
        query_type: str = "rows",
        include_nulls: bool = False,
    ) -> list[dict[str, Any]]:
        if query_type == "count":
            count_val = rows[0].get("row_count", 0) if rows else 0
            return [{"row_count": count_val}]

        return [
            self._format_single_row(row, include_nulls=include_nulls)
            for row in rows
        ]

    