from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, timedelta
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from scripts.lib.excel.column import DateTimeColumn
from scripts.lib.excel.keys import KeyLexer
from softmaxx.config import (
    AppConfig,
    DatabaseConfig,
    get_database_config,
    get_logger_config,
)

logger = logging.getLogger(__name__)

INSERT_CLEAN_SQL = """
INSERT INTO excel_clean_kv (
    record_hash,
    raw_record_hash,
    source_name,
    meta_data,
    fields,
    norm_tokens,
    period_info,
    updated_at
)
VALUES (
    %(record_hash)s,
    %(raw_record_hash)s,
    %(source_name)s,
    %(meta_data)s,
    %(fields)s,
    %(norm_tokens)s,
    %(period_info)s,
    NOW()
);
"""


def _tokens_key(tokens: list[str], source_name: str | None = None) -> tuple[tuple[str, ...], str | None]:
    norm_src = source_name.upper() if isinstance(source_name, str) and source_name else None
    return (tuple(tokens), norm_src)


def _compute_clean_record_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _collect_tokens(target: list[str], new_tokens: list[str]) -> None:
    for tok in new_tokens:
        if tok and tok not in target:
            target.append(tok)


def load_schema_lookup(conn: psycopg.Connection[Any]) -> dict[tuple[tuple[str, ...], str | None], dict[str, Any]]:
    sql = """
        SELECT tokens_hash, norm_field, composite_key, data_type, tokens, norm_source
        FROM excel_kv_schema
    """
    lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] = {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql)
        for row in cur:
            tokens = row.get("tokens") or []
            if not isinstance(tokens, list) or not tokens:
                continue
            token_tuple = tuple(str(t) for t in tokens)
            sources = row.get("norm_source") or []
            if isinstance(sources, list) and sources:
                for src in sources:
                    lookup[_tokens_key(token_tuple, str(src))] = row
            else:
                lookup[_tokens_key(token_tuple, None)] = row
    return lookup


def resolve_schema_entry(
    raw_label: str,
    source_name: str,
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[str]]:
    parsed = lexer.parse(raw_label)
    tokens = [t for t in parsed.tokens if not DateTimeColumn.is_date_or_period(t)]
    if not tokens:
        return None, []

    token_tuple = tuple(tokens)
    entry = schema_lookup.get(_tokens_key(token_tuple, source_name)) or schema_lookup.get(
        _tokens_key(token_tuple, None)
    )
    return entry, tokens


def _map_required_key(
    key_str: str,
    val: Any,
    source_name: str,
    raw_record_hash: str,
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
    cleaned_fields: dict[str, Any],
    norm_tokens: list[str] | None,
) -> None:
    entry, key_tokens = resolve_schema_entry(key_str, source_name, lexer, schema_lookup)
    if not entry or not entry.get("norm_field"):
        raise ValueError(
            f"Unmapped field key {key_str!r} for source_name={source_name!r} "
            f"(raw_record_hash={raw_record_hash}, tokens={key_tokens})"
        )

    norm_field = str(entry["norm_field"])
    cleaned_fields[norm_field] = val
    if norm_tokens is not None:
        _collect_tokens(norm_tokens, key_tokens)
        _collect_tokens(norm_tokens, [t for t in (entry.get("tokens") or []) if isinstance(t, str)])


def _extract_col_period_info(raw_fields: dict[str, Any], norm_tokens: list[str] | None) -> dict[str, Any] | None:
    col_key_val = raw_fields.get("col_key")
    if not isinstance(col_key_val, str) or not col_key_val.strip():
        return None

    period_info = DateTimeColumn.extract_period_info(col_key_val)
    if period_info and norm_tokens is not None and isinstance(period_info.get("tokens"), list):
        _collect_tokens(norm_tokens, [str(t) for t in period_info["tokens"]])
    return period_info


def add_log_timestamps(fields: dict[str, Any]) -> None:
    posting_raw = _first_present(fields, ("posting_date", "POSTING_DATE", "Posting Date"))
    start_raw = _first_present(fields, ("start_time", "START_TIME", "Start Time"))
    duration_raw = _first_present(fields, ("duration", "DURATION", "Duration"))
    fallback_hours = _first_present(
        fields,
        (
            "stopage_hours",
            "stoppage_hours",
            "STOPAGE_HOURS",
            "STOPPAGE_HOURS",
            "Stopage Hours",
            "Stoppage Hours",
        ),
    )
    if isinstance(fallback_hours, bool):
        fallback_hours = None

    posting_parsed = DateTimeColumn.parse_value(posting_raw)
    start_clock = DateTimeColumn.parse_clock_time(start_raw)
    duration = DateTimeColumn.parse_time_delta(duration_raw, fallback_hours=fallback_hours)

    if posting_parsed is not None and start_clock is not None and duration is not None:
        posting_date = posting_parsed.date() if isinstance(posting_parsed, datetime) else posting_parsed
        if isinstance(posting_date, date) and isinstance(duration, timedelta):
            start_dt = datetime.combine(posting_date, start_clock)
            end_dt = start_dt + duration
            fields["computed_start_time"] = start_dt.isoformat()
            fields["computed_end_time"] = end_dt.isoformat()


def _finalize_clean_record(
    raw_record_hash: str,
    source_name: str,
    meta_data: dict[str, Any],
    cleaned_fields: dict[str, Any],
    norm_tokens: list[str],
    period_info: dict[str, Any] | None,
) -> dict[str, Any]:
    hash_input = {
        "raw_record_hash": raw_record_hash,
        "source_name": source_name,
        "meta_data": meta_data,
        "fields": cleaned_fields,
        "norm_tokens": norm_tokens,
        "period_info": period_info,
    }
    return {
        "record_hash": _compute_clean_record_hash(hash_input),
        "raw_record_hash": raw_record_hash,
        "source_name": source_name,
        "meta_data": meta_data,
        "fields": cleaned_fields,
        "norm_tokens": norm_tokens,
        "period_info": period_info,
    }


def enrich_log_row(
    raw_row: dict[str, Any],
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
) -> dict[str, Any]:
    raw_record_hash = str(raw_row["record_hash"])
    source_name = "LOG"
    meta_data = dict(raw_row.get("meta_data") or {})
    raw_fields = raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}

    cleaned_fields: dict[str, Any] = {}
    for k, val in raw_fields.items():
        _map_required_key(
            key_str=str(k),
            val=val,
            source_name=source_name,
            raw_record_hash=raw_record_hash,
            lexer=lexer,
            schema_lookup=schema_lookup,
            cleaned_fields=cleaned_fields,
            norm_tokens=None,
        )

    add_log_timestamps(cleaned_fields)
    return _finalize_clean_record(
        raw_record_hash=raw_record_hash,
        source_name=source_name,
        meta_data=meta_data,
        cleaned_fields=cleaned_fields,
        norm_tokens=[],
        period_info=None,
    )


def enrich_performance_row(
    raw_row: dict[str, Any],
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
) -> dict[str, Any]:
    raw_record_hash = str(raw_row["record_hash"])
    source_name = "PERFORMANCE"
    meta_data = dict(raw_row.get("meta_data") or {})
    raw_fields = raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}

    cleaned_fields: dict[str, Any] = {}
    norm_tokens: list[str] = []
    period_info = _extract_col_period_info(raw_fields, norm_tokens)
    has_cell_value = "value" in raw_fields
    cell_value = raw_fields.get("value")

    for k, val in raw_fields.items():
        key_str = str(k)
        if key_str == "value":
            continue

        if key_str in {"row_key", "col_key"}:
            if isinstance(val, str) and val.strip() and not DateTimeColumn.is_date_or_period(val):
                val_entry, val_tokens = resolve_schema_entry(val.strip(), source_name, lexer, schema_lookup)
                if not val_entry or not val_entry.get("norm_field"):
                    raise ValueError(
                        f"Unmapped {key_str} label {val.strip()!r} for source_name={source_name!r} "
                        f"(raw_record_hash={raw_record_hash}, tokens={val_tokens})"
                    )
                norm_val_field = str(val_entry["norm_field"])
                if has_cell_value:
                    cleaned_fields[norm_val_field] = cell_value
                _collect_tokens(norm_tokens, val_tokens)
                _collect_tokens(norm_tokens, [t for t in (val_entry.get("tokens") or []) if isinstance(t, str)])
            continue

        _map_required_key(
            key_str=key_str,
            val=val,
            source_name=source_name,
            raw_record_hash=raw_record_hash,
            lexer=lexer,
            schema_lookup=schema_lookup,
            cleaned_fields=cleaned_fields,
            norm_tokens=norm_tokens,
        )

    return _finalize_clean_record(
        raw_record_hash=raw_record_hash,
        source_name=source_name,
        meta_data=meta_data,
        cleaned_fields=cleaned_fields,
        norm_tokens=norm_tokens,
        period_info=period_info,
    )


def enrich_quality_row(
    raw_row: dict[str, Any],
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
) -> dict[str, Any]:
    raw_record_hash = str(raw_row["record_hash"])
    source_name = "QUALITY"
    meta_data = dict(raw_row.get("meta_data") or {})
    raw_fields = raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}

    cleaned_fields: dict[str, Any] = {}
    norm_tokens: list[str] = []
    period_info = _extract_col_period_info(raw_fields, norm_tokens)

    for k, val in raw_fields.items():
        key_str = str(k)
        if key_str == "value":
            cleaned_fields["value"] = val
            continue

        if key_str in {"row_key", "col_key"}:
            if isinstance(val, str) and val.strip() and not DateTimeColumn.is_date_or_period(val):
                val_entry, val_tokens = resolve_schema_entry(val.strip(), source_name, lexer, schema_lookup)
                if not val_entry or not val_entry.get("norm_field"):
                    raise ValueError(
                        f"Unmapped {key_str} label {val.strip()!r} for source_name={source_name!r} "
                        f"(raw_record_hash={raw_record_hash}, tokens={val_tokens})"
                    )
                _collect_tokens(norm_tokens, val_tokens)
                _collect_tokens(norm_tokens, [t for t in (val_entry.get("tokens") or []) if isinstance(t, str)])
            continue

        _map_required_key(
            key_str=key_str,
            val=val,
            source_name=source_name,
            raw_record_hash=raw_record_hash,
            lexer=lexer,
            schema_lookup=schema_lookup,
            cleaned_fields=cleaned_fields,
            norm_tokens=norm_tokens,
        )

    return _finalize_clean_record(
        raw_record_hash=raw_record_hash,
        source_name=source_name,
        meta_data=meta_data,
        cleaned_fields=cleaned_fields,
        norm_tokens=norm_tokens,
        period_info=period_info,
    )


def enrich_row(
    raw_row: dict[str, Any],
    lexer: KeyLexer,
    schema_lookup: dict[tuple[tuple[str, ...], str | None], dict[str, Any]],
) -> dict[str, Any]:
    source_name = str(raw_row["source_name"]).upper()
    if source_name == "LOG":
        return enrich_log_row(raw_row, lexer=lexer, schema_lookup=schema_lookup)
    if source_name == "PERFORMANCE":
        return enrich_performance_row(raw_row, lexer=lexer, schema_lookup=schema_lookup)
    if source_name == "QUALITY":
        return enrich_quality_row(raw_row, lexer=lexer, schema_lookup=schema_lookup)
    raise ValueError(f"Unsupported source_name={source_name!r} (raw_record_hash={raw_row.get('record_hash')})")


def _to_db_params(enriched: dict[str, Any]) -> dict[str, Any]:
    period_info = enriched["period_info"]
    return {
        "record_hash": enriched["record_hash"],
        "raw_record_hash": enriched["raw_record_hash"],
        "source_name": enriched["source_name"],
        "meta_data": Jsonb(enriched["meta_data"]),
        "fields": Jsonb(enriched["fields"]),
        "norm_tokens": Jsonb(enriched["norm_tokens"]),
        "period_info": Jsonb(period_info) if period_info is not None else None,
    }


def run_process(
    source_name: str | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> int:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()

    lexer = KeyLexer(drop_fillers=False)
    select_sql = """
        SELECT record_hash, source_name, meta_data, fields
        FROM excel_kv
    """
    params: list[Any] = []
    if source_name:
        select_sql += " WHERE UPPER(source_name) = %s"
        params.append(source_name.upper())

    inserted = 0
    with psycopg.connect(db_string) as conn:
        schema_lookup = load_schema_lookup(conn)
        with conn.cursor(row_factory=dict_row) as read_cur, conn.cursor() as write_cur:
            read_cur.execute(select_sql, params)
            batch: list[dict[str, Any]] = []
            for raw_row in read_cur:
                enriched = enrich_row(raw_row, lexer=lexer, schema_lookup=schema_lookup)
                if dry_run and verbose:
                    logger.info("[clean_kv] %s", json.dumps(enriched, sort_keys=True, default=str))
                batch.append(_to_db_params(enriched))
                if len(batch) >= 500:
                    if not dry_run:
                        write_cur.executemany(INSERT_CLEAN_SQL, batch)
                    inserted += len(batch)
                    batch.clear()

            if batch:
                if not dry_run:
                    write_cur.executemany(INSERT_CLEAN_SQL, batch)
                inserted += len(batch)

        if not dry_run:
            conn.commit()

    if verbose:
        logger.info("Processed %d records (source_name=%s, dry_run=%s)", inserted, source_name or "ALL", dry_run)

    return inserted


def main() -> None:
    run_process(source_name=None, dry_run=False, verbose=True)


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
    