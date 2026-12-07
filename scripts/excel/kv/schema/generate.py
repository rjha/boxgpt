from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
from typing import Any
import psycopg
from psycopg.rows import dict_row
from scripts.constants import XOUT_DIR
from scripts.lib.excel.column import DateTimeColumn
from scripts.lib.excel.keys import KeyLexer, guess_value_type
from softmaxx.config import (
    AppConfig,
    DatabaseConfig,
    get_database_config,
    get_logger_config,
)

logger = logging.getLogger(__name__)


def merge_types(existing: str | None, candidate: str) -> str:
    if existing is None:
        return candidate
    if existing == "str" or candidate == "str":
        return "str"
    if existing == candidate:
        return existing
    if {existing, candidate} == {"int", "float"}:
        return "float"
    return "str"


def compute_tokens_hash(tokens: list[str]) -> str:
    payload = json.dumps(tokens, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_field_candidates(raw_fields: dict[str, Any]) -> list[tuple[str, Any]]:
    record_val = raw_fields.get("value")
    candidates: list[tuple[str, Any]] = []

    row_key_val = raw_fields.get("row_key")
    if isinstance(row_key_val, str) and row_key_val.strip():
        candidates.append((row_key_val.strip(), record_val))

    col_key_val = raw_fields.get("col_key")
    if isinstance(col_key_val, str) and col_key_val.strip():
        candidates.append((col_key_val.strip(), record_val))

    skip_keys = {"row_key", "col_key", "value"}
    for k, v in raw_fields.items():
        if k in skip_keys:
            continue
        if isinstance(k, str) and k.strip():
            candidates.append((k.strip(), v))

    return candidates


def run_process(
    output_path: Path,
    drop_fillers: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()

    lexer = KeyLexer(drop_fillers=drop_fillers)
    entries_by_hash: dict[str, dict[str, Any]] = {}
    type_tracker: dict[str, str | None] = {}
    row_count = 0

    sql = """
        SELECT source_name, fields
        FROM excel_kv
    """

    with psycopg.connect(db_string, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            for row in cur:
                row_count += 1

                norm_source = row.get("source_name") or "UNKNOWN"
                raw_fields = row.get("fields")
                if not isinstance(raw_fields, dict):
                    continue

                for raw_candidate, sample_val in extract_field_candidates(raw_fields):
                    if DateTimeColumn.is_date_or_period(raw_candidate):
                        continue

                    parsed = lexer.parse(raw_candidate)
                    filtered_tokens = [
                        tok for tok in parsed.tokens
                        if not DateTimeColumn.is_date_or_period(tok)
                    ]
                    if not filtered_tokens:
                        continue

                    norm_field = "_".join(filtered_tokens)
                    tokens_hash = compute_tokens_hash(filtered_tokens)
                    guessed_type = guess_value_type(sample_val)

                    if tokens_hash not in entries_by_hash:
                        entries_by_hash[tokens_hash] = {
                            "tokens": filtered_tokens,
                            "composite_key": parsed.composite_key,
                            "raw_keys": [raw_candidate],
                            "data_type": guessed_type,
                            "norm_field": norm_field,
                            "description": "",
                            "norm_source": [norm_source],
                            "tokens_hash": tokens_hash,
                        }
                        type_tracker[tokens_hash] = guessed_type
                    else:
                        entry = entries_by_hash[tokens_hash]
                        if raw_candidate not in entry["raw_keys"]:
                            entry["raw_keys"].append(raw_candidate)

                        if norm_source not in entry["norm_source"]:
                            entry["norm_source"].append(norm_source)
                            entry["norm_source"].sort()

                        merged = merge_types(type_tracker[tokens_hash], guessed_type)
                        type_tracker[tokens_hash] = merged
                        entry["data_type"] = merged

    result = {
        "scanned_rows": row_count,
        "fields": list(entries_by_hash.values()),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if verbose:
        logger.info(
            "Profiled %d rows -> %d distinct token schema entries written to %s",
            row_count,
            len(entries_by_hash),
            output_path,
        )

    return result


def main() -> None:
    output_path = XOUT_DIR / "excel" / "kv" / "schema.json"
    run_process(
        output_path=output_path,
        drop_fillers=False,
        verbose=True,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()