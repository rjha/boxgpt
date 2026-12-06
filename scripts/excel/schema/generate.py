from __future__ import annotations
import hashlib
import json
import logging
import re
from datetime import date, datetime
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


logger = logging.getLogger(__name__)


TIME_DATE_PATTERNS = [
    re.compile(r"^\s*q[1-4]\s*/?\s*\d{2,4}(?:\s*[-/]\s*\d{2,4})?\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:fy|cy|h[12])\s*[-_/]?\s*\d{2,4}(?:\s*[-_/]\s*\d{2,4})?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?(?:[t\s].*)?$", re.IGNORECASE),
    re.compile(r"^\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\s*$"),
    re.compile(r"^\s*\d{4}\s*[-/]\s*\d{2,4}\s*$"),
    re.compile(
        r"^\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s*[-_/\s]?\s*\d{2,4}\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*$"),
]


def classify_source(source_name: str) -> str | None:
    if source_name.startswith("quality"):
        return "QUALITY"
    if "stoppage" in source_name:
        return "LOG"
    if source_name.startswith("plant_performance"):
        return "PERFORMANCE"
    return None


def is_time_or_date_value(val: Any) -> bool:
    if isinstance(val, (date, datetime)):
        return True
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return False
    return any(pat.match(s) for pat in TIME_DATE_PATTERNS)


def split_tokens(raw_name: str) -> list[str]:
    if "/" not in raw_name:
        cleaned = raw_name.strip()
        return [cleaned] if cleaned else []
    return [part.strip() for part in raw_name.split("/") if part.strip()]


def to_norm_field(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_name.strip().upper())
    return re.sub(r"_+", "_", cleaned).strip("_")


def compute_norm_hash(norm_field: str) -> str:
    return hashlib.sha256(norm_field.encode("utf-8")).hexdigest()


def guess_value_type(value: Any) -> str:
    if value is None or value == "":
        return "str"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, (datetime, date)):
        return "datetime"
    if isinstance(value, (dict, list)):
        return "json"

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return "str"
        try:
            int(s)
            return "int"
        except ValueError:
            pass
        try:
            float(s)
            return "float"
        except ValueError:
            pass
        try:
            datetime.fromisoformat(s)
            return "datetime"
        except ValueError:
            pass

    return "str"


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

    raw_row_val = raw_fields.get("raw_row_key")
    if isinstance(raw_row_val, str) and raw_row_val.strip():
        candidates.append((raw_row_val.strip(), record_val))

    raw_col_val = raw_fields.get("raw_col_key")
    if isinstance(raw_col_val, str) and raw_col_val.strip():
        candidates.append((raw_col_val.strip(), record_val))

    skip_keys = {"row_key", "col_key", "raw_row_key", "raw_col_key", "value"}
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
        FROM plant_log_kv
    """

    with psycopg.connect(db_string, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            for row in cur:
                row_count += 1
                source_name: str = row["source_name"]
                norm_source = classify_source(source_name)
                if norm_source is None:
                    unclassified_sources.add(source_name)
                    continue

                raw_fields = row["fields"]
                if not isinstance(raw_fields, dict):
                    continue

                for raw_candidate, sample_val in extract_field_candidates(raw_fields):
                    if is_time_or_date_value(raw_candidate):
                        continue

                    for token in split_tokens(raw_candidate):
                        if is_time_or_date_value(token):
                            continue

                        norm_field = to_norm_field(token)
                        if not norm_field:
                            continue

                        field_hash = compute_norm_hash(norm_field)
                        guessed_type = guess_value_type(sample_val)

                        if field_hash not in entries_by_hash:
                            entries_by_hash[field_hash] = {
                                "db_field": [token],
                                "data_type": guessed_type,
                                "norm_field": norm_field,
                                "description": "",
                                "norm_source": [norm_source],
                                "db_field_hash": field_hash,
                            }
                            type_tracker[field_hash] = guessed_type
                        else:
                            entry = entries_by_hash[field_hash]
                            if token not in entry["db_field"]:
                                entry["db_field"].append(token)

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
    schema_path = XOUT_DIR / "excel" / "schema" / "kv_schema.json"
    run_process(
        output_path=schema_path,
        verbose=False,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
