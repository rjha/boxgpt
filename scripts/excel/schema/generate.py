from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import psycopg
from psycopg.rows import dict_row
from scripts.constants import XOUT_DIR
from softmaxx.config import (
    AppConfig, 
    DatabaseConfig,
    get_logger_config, 
    get_database_config
)
from scripts.lib.excel.keys import (
    to_norm_field,
    compute_norm_hash,
    guess_value_type,
    split_tokens
)
from scripts.lib.excel.column import DateTimeColumn


logger = logging.getLogger(__name__)


def merge_types(existing: str | None, candidate: str) -> str:
    if existing is None or existing == "str":
        return candidate
    if candidate == "str" or existing == candidate:
        return candidate if existing is None else existing
    if {existing, candidate} == {"int", "float"}:
        return "float"
    return "str"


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
    verbose: bool = False,
) -> dict[str, Any]:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()

    entries_by_hash: dict[str, dict[str, Any]] = {}
    type_tracker: dict[str, str | None] = {}
    unclassified_sources: set[str] = set()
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

                norm_source = row["source_name"]
                raw_fields = row["fields"]
                if not isinstance(raw_fields, dict):
                    continue

                for raw_candidate, sample_val in extract_field_candidates(raw_fields):
                    if DateTimeColumn.is_date_or_period(raw_candidate):
                        continue
                    
                    for token in split_tokens(raw_candidate):
                        if DateTimeColumn.is_date_or_period(token):
                            continue
                        norm_field = to_norm_field(token)
                        if not norm_field:
                            continue

                        field_hash = compute_norm_hash(norm_field)
                        guessed_type = guess_value_type(sample_val)

                        if field_hash not in entries_by_hash:
                            entries_by_hash[field_hash] = {
                                "tokens": [token],
                                "data_type": guessed_type,
                                "norm_field": norm_field,
                                "description": "",
                                "norm_source": [norm_source],
                                "tokens_hash": field_hash,
                            }
                            type_tracker[field_hash] = guessed_type
                        else:
                            entry = entries_by_hash[field_hash]
                            if token not in entry["tokens"]:
                                entry["tokens"].append(token)

                            if norm_source not in entry["norm_source"]:
                                entry["norm_source"].append(norm_source)
                                entry["norm_source"].sort()

                            merged = merge_types(type_tracker[field_hash], guessed_type)
                            type_tracker[field_hash] = merged
                            entry["data_type"] = merged

    result = {
        "scanned_rows": row_count,
        "unclassified_sources": sorted(unclassified_sources),
        "fields": list(entries_by_hash.values()),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if verbose:
        logger.info(
            "Profiled %d rows -> %d distinct token fields written to %s",
            row_count,
            len(entries_by_hash),
            output_path,
        )

    return result

def main() -> None:
    output_path = XOUT_DIR / "excel" / "kv" / "schema.json"
    run_process(
        output_path=output_path,
        verbose=False,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
