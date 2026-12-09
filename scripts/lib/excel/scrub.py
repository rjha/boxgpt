from __future__ import annotations
import re
from datetime import date, datetime, timedelta
from typing import Any
from scripts.lib.excel import tide
from scripts.lib.excel.column import DateTimeColumn
from scripts.lib.excel.keys import KeyLexer


_HHMM_PATTERN = re.compile(r"^\s*(\d+):([0-5]\d)(?::([0-5]\d(?:\.\d+)?))?\s*$")


class LogRecord:
    """Enriches LOG stoppage records and normalizes DURATION to numeric minutes."""

    source_name = "LOG"

    def __init__(
        self,
        raw_row: dict[str, Any],
        lexer: KeyLexer,
        schema_lookup: tide.SchemaLookup,
        config: dict[str, Any],
    ) -> None:
        self.raw_record_hash = str(raw_row["record_hash"])
        self.meta_data = dict(raw_row.get("meta_data") or {})
        self.raw_fields = (
            raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}
        )
        self.lexer = lexer
        self.schema_lookup = schema_lookup
        self.config = config

    def _parse_duration_minutes(self, raw_val: Any) -> int | float | None:
        if raw_val is None or isinstance(raw_val, bool):
            return None
        if isinstance(raw_val, (int, float)):
            return raw_val
        if isinstance(raw_val, str):
            trimmed = raw_val.strip()
            if not trimmed:
                return None

            match = _HHMM_PATTERN.match(trimmed)
            if match:
                hours = int(match.group(1))
                minutes = int(match.group(2))
                seconds = float(match.group(3)) if match.group(3) else 0.0
                total_minutes = hours * 60 + minutes + (seconds / 60.0)
                return int(total_minutes) if total_minutes.is_integer() else round(total_minutes, 4)

            try:
                num = float(trimmed)
                return int(num) if num.is_integer() else num
            except ValueError:
                return None
        return None

    def _normalize_duration(self, fields: dict[str, Any]) -> timedelta | None:
        aliases = self.config.get("log_aliases", {})
        duration_keys = aliases.get("duration", ["DURATION", "duration", "Duration"])

        for key in duration_keys:
            if key in fields:
                minutes = self._parse_duration_minutes(fields[key])
                if minutes is not None:
                    fields[key] = minutes
                    return timedelta(minutes=float(minutes))
                fields[key] = None
                return None
        return None

    def _add_timestamps(self, fields: dict[str, Any]) -> None:
        aliases = self.config.get("log_aliases", {})
        posting_raw = tide.first_present(fields, aliases.get("posting_date", []))
        start_raw = tide.first_present(fields, aliases.get("start_time", []))
        fallback_hours = tide.first_present(fields, aliases.get("fallback_hours", []))
        if isinstance(fallback_hours, bool):
            fallback_hours = None

        duration_td = self._normalize_duration(fields)
        if duration_td is None:
            duration_raw = tide.first_present(fields, aliases.get("duration", []))
            duration_td = DateTimeColumn.parse_time_delta(
                duration_raw, fallback_hours=fallback_hours
            )

        posting_parsed = DateTimeColumn.parse_value(posting_raw)
        start_clock = DateTimeColumn.parse_clock_time(start_raw)

        if posting_parsed is not None and start_clock is not None and duration_td is not None:
            posting_date = (
                posting_parsed.date()
                if isinstance(posting_parsed, datetime)
                else posting_parsed
            )
            if isinstance(posting_date, date) and isinstance(duration_td, timedelta):
                start_dt = datetime.combine(posting_date, start_clock)
                end_dt = start_dt + duration_td
                fields["computed_start_time"] = start_dt.isoformat()
                fields["computed_end_time"] = end_dt.isoformat()

    def enrich(self) -> dict[str, Any]:
        cleaned_fields: dict[str, Any] = {}
        for k, val in self.raw_fields.items():
            tide.map_required_key(
                key_str=str(k),
                val=val,
                source_name=self.source_name,
                raw_record_hash=self.raw_record_hash,
                lexer=self.lexer,
                schema_lookup=self.schema_lookup,
                cleaned_fields=cleaned_fields,
                norm_tokens=None,
            )

        self._add_timestamps(cleaned_fields)
        return tide.finalize_record(
            raw_record_hash=self.raw_record_hash,
            source_name=self.source_name,
            meta_data=self.meta_data,
            cleaned_fields=cleaned_fields,
            norm_tokens=[],
            period_info=None,
        )


class PerformanceRecord:
    """Enriches PERFORMANCE grid records."""

    source_name = "PERFORMANCE"

    def __init__(
        self,
        raw_row: dict[str, Any],
        lexer: KeyLexer,
        schema_lookup: tide.SchemaLookup,
        config: dict[str, Any],
    ) -> None:
        self.raw_record_hash = str(raw_row["record_hash"])
        self.meta_data = dict(raw_row.get("meta_data") or {})
        self.raw_fields = (
            raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}
        )
        self.lexer = lexer
        self.schema_lookup = schema_lookup
        self.config = config

    def _apply_axis_key(
        self,
        key_str: str,
        val: Any,
        cell_value: Any,
        has_cell_value: bool,
        cleaned_fields: dict[str, Any],
        norm_tokens: list[str],
    ) -> None:
        if not (isinstance(val, str) and val.strip() and not DateTimeColumn.is_date_or_period(val)):
            return
        entry, val_tokens = tide.resolve_schema_entry(
            val.strip(), self.source_name, self.lexer, self.schema_lookup
        )
        if not entry or not entry.get("norm_field"):
            raise ValueError(
                f"Unmapped {key_str} label {val.strip()!r} for source_name={self.source_name!r} "
                f"(raw_record_hash={self.raw_record_hash}, tokens={val_tokens})"
            )
        if has_cell_value:
            cleaned_fields[str(entry["norm_field"])] = cell_value
        tide.collect_tokens(norm_tokens, val_tokens)
        tide.collect_tokens(
            norm_tokens, [t for t in (entry.get("tokens") or []) if isinstance(t, str)]
        )

    def enrich(self) -> dict[str, Any]:
        axis_keys = set(self.config.get("grid_axis_keys", ["row_key", "col_key"]))
        value_key = str(self.config.get("cell_value_key", "value"))

        cleaned_fields: dict[str, Any] = {}
        norm_tokens: list[str] = []
        period_info = tide.extract_col_period_info(self.raw_fields, norm_tokens)
        has_cell_value = value_key in self.raw_fields
        cell_value = self.raw_fields.get(value_key)

        for k, val in self.raw_fields.items():
            key_str = str(k)
            if key_str == value_key:
                continue
            if key_str in axis_keys:
                self._apply_axis_key(
                    key_str=key_str,
                    val=val,
                    cell_value=cell_value,
                    has_cell_value=has_cell_value,
                    cleaned_fields=cleaned_fields,
                    norm_tokens=norm_tokens,
                )
                continue
            tide.map_required_key(
                key_str=key_str,
                val=val,
                source_name=self.source_name,
                raw_record_hash=self.raw_record_hash,
                lexer=self.lexer,
                schema_lookup=self.schema_lookup,
                cleaned_fields=cleaned_fields,
                norm_tokens=norm_tokens,
            )

        return tide.finalize_record(
            raw_record_hash=self.raw_record_hash,
            source_name=self.source_name,
            meta_data=self.meta_data,
            cleaned_fields=cleaned_fields,
            norm_tokens=norm_tokens,
            period_info=period_info,
        )



class QualityRecord:
    """Enriches QUALITY records."""

    source_name = "QUALITY"

    def __init__(
        self,
        raw_row: dict[str, Any],
        lexer: KeyLexer,
        schema_lookup: tide.SchemaLookup,
        config: dict[str, Any],
    ) -> None:
        self.raw_record_hash = str(raw_row["record_hash"])
        self.meta_data = dict(raw_row.get("meta_data") or {})
        self.raw_fields = (
            raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}
        )
        self.lexer = lexer
        self.schema_lookup = schema_lookup
        self.config = config

    def _collect_axis_tokens(self, val: Any, norm_tokens: list[str]) -> None:
        if not (isinstance(val, str) and val.strip() and not DateTimeColumn.is_date_or_period(val)):
            return
        entry, val_tokens = tide.resolve_schema_entry(
            val.strip(), self.source_name, self.lexer, self.schema_lookup
        )
        if not entry or not entry.get("norm_field"):
            raise ValueError(
                f"Unmapped quality axis label {val.strip()!r} for source_name={self.source_name!r} "
                f"(raw_record_hash={self.raw_record_hash}, tokens={val_tokens})"
            )
        tide.collect_tokens(norm_tokens, val_tokens)
        tide.collect_tokens(
            norm_tokens, [t for t in (entry.get("tokens") or []) if isinstance(t, str)]
        )

    def enrich(self) -> dict[str, Any]:
        axis_keys = set(self.config.get("grid_axis_keys", ["row_key", "col_key"]))
        value_key = str(self.config.get("cell_value_key", "value"))

        cleaned_fields: dict[str, Any] = {}
        norm_tokens: list[str] = []
        period_info = tide.extract_col_period_info(self.raw_fields, norm_tokens)

        for k, val in self.raw_fields.items():
            key_str = str(k)
            if key_str == value_key:
                cleaned_fields[value_key] = val
                continue
            if key_str in axis_keys:
                self._collect_axis_tokens(val, norm_tokens)
                continue
            tide.map_required_key(
                key_str=key_str,
                val=val,
                source_name=self.source_name,
                raw_record_hash=self.raw_record_hash,
                lexer=self.lexer,
                schema_lookup=self.schema_lookup,
                cleaned_fields=cleaned_fields,
                norm_tokens=norm_tokens,
            )

        return tide.finalize_record(
            raw_record_hash=self.raw_record_hash,
            source_name=self.source_name,
            meta_data=self.meta_data,
            cleaned_fields=cleaned_fields,
            norm_tokens=norm_tokens,
            period_info=period_info,
        )