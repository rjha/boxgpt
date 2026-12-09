from __future__ import annotations
import hashlib
import json
import logging
from collections.abc import Callable
from typing import Any, Protocol
import psycopg
from psycopg.rows import dict_row
from scripts.lib.excel.column import DateTimeColumn
from scripts.lib.excel.keys import KeyLexer


logger = logging.getLogger(__name__)


SchemaLookup = dict[tuple[tuple[str, ...], str | None], dict[str, Any]]

class ScrubbableRecord(Protocol):
    """Contract any shape record implements."""

    def enrich(self) -> dict[str, Any]:
        ...


RecordBuilder = Callable[
    [dict[str, Any], KeyLexer, SchemaLookup, dict[str, Any]],
    ScrubbableRecord,
]


def tokens_key(
    tokens: list[str], source_name: str | None = None
) -> tuple[tuple[str, ...], str | None]:
    norm_src = source_name.upper() if isinstance(source_name, str) and source_name else None
    return (tuple(tokens), norm_src)


def compute_record_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def first_present(mapping: dict[str, Any], keys: list[str] | tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def collect_tokens(target: list[str], new_tokens: list[str]) -> None:
    for tok in new_tokens:
        if tok and tok not in target:
            target.append(tok)


def load_schema_lookup(conn: psycopg.Connection[Any]) -> SchemaLookup:
    sql = """
        SELECT tokens_hash, norm_field, composite_key, data_type, tokens, norm_source
        FROM excel_kv_schema
    """
    lookup: SchemaLookup = {}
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
                    lookup[tokens_key(token_tuple, str(src))] = row
            else:
                lookup[tokens_key(token_tuple, None)] = row
    return lookup


def resolve_schema_entry(
    raw_label: str,
    source_name: str,
    lexer: KeyLexer,
    schema_lookup: SchemaLookup,
) -> tuple[dict[str, Any] | None, list[str]]:
    parsed = lexer.parse(raw_label)
    tokens = [t for t in parsed.tokens if not DateTimeColumn.is_date_or_period(t)]
    if not tokens:
        return None, []

    token_tuple = tuple(tokens)
    entry = schema_lookup.get(tokens_key(token_tuple, source_name)) or schema_lookup.get(
        tokens_key(token_tuple, None)
    )
    return entry, tokens


def map_required_key(
    key_str: str,
    val: Any,
    source_name: str,
    raw_record_hash: str,
    lexer: KeyLexer,
    schema_lookup: SchemaLookup,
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
        collect_tokens(norm_tokens, key_tokens)
        collect_tokens(
            norm_tokens, [t for t in (entry.get("tokens") or []) if isinstance(t, str)]
        )


def extract_col_period_info(
    raw_fields: dict[str, Any], norm_tokens: list[str] | None
) -> dict[str, Any] | None:
    col_key_val = raw_fields.get("col_key")
    if not isinstance(col_key_val, str) or not col_key_val.strip():
        return None

    period_info = DateTimeColumn.extract_period_info(col_key_val)
    if period_info and norm_tokens is not None and isinstance(period_info.get("tokens"), list):
        collect_tokens(norm_tokens, [str(t) for t in period_info["tokens"]])
    return period_info


def finalize_record(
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
        "record_hash": compute_record_hash(hash_input),
        "raw_record_hash": raw_record_hash,
        "source_name": source_name,
        "meta_data": meta_data,
        "fields": cleaned_fields,
        "norm_tokens": norm_tokens,
        "period_info": period_info,
    }

