from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import psycopg
from psycopg.types.json import Jsonb
from scripts.constants import XOUT_DIR
from softmaxx.config import (
    AppConfig, 
    DatabaseConfig,
    get_logger_config, 
    get_database_config
)


logger = logging.getLogger(__name__)

DATA_TYPE_TO_INT: dict[str, int] = {
    "str": 0,
    "int": 1,
    "float": 2,
    "bool": 3,
    "datetime": 4,
    "json": 5,
}

INSERT_SQL = """
INSERT INTO plant_log_kv_schema (
    db_field_hash,
    norm_field,
    raw_tokens,
    data_type,
    norm_source,
    description,
    updated_at
)
VALUES (
    %(db_field_hash)s,
    %(norm_field)s,
    %(raw_tokens)s,
    %(data_type)s,
    %(norm_source)s,
    %(description)s,
    NOW()
);
"""


def parse_data_type(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        return DATA_TYPE_TO_INT.get(val.strip().lower(), 0)
    return 0


def load_schema_rows(json_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw_items = payload.get("fields", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("Expected JSON list or dict with 'fields' list.")

    rows: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        field_hash = str(item.get("db_field_hash", "")).strip()
        norm_field = str(item.get("norm_field", "")).strip()
        if not field_hash or not norm_field:
            continue

        raw_tokens = item.get("raw_tokens", item.get("db_field", []))
        if isinstance(raw_tokens, str):
            raw_tokens = [raw_tokens]
        elif not isinstance(raw_tokens, list):
            raw_tokens = []

        norm_source = item.get("norm_source", [])
        if isinstance(norm_source, str):
            norm_source = [norm_source]
        elif not isinstance(norm_source, list):
            norm_source = []

        rows.append(
            {
                "db_field_hash": field_hash,
                "norm_field": norm_field,
                "raw_tokens": Jsonb(raw_tokens),
                "data_type": parse_data_type(item.get("data_type")),
                "norm_source": Jsonb(norm_source),
                "description": str(item.get("description") or ""),
            }
        )
    return rows


def run_process(
    source_path: Path,
    verbose: bool = False,
) -> int:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()

    rows = load_schema_rows(source_path)
    if not rows:
        return 0

    with psycopg.connect(db_string) as conn:
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, rows)
        conn.commit()

    return len(rows)

def main() -> None:
    schema_path = XOUT_DIR / "excel" / "schema" / "kv_schema.json"
    run_process(
        source_path=schema_path,
        verbose=False,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
