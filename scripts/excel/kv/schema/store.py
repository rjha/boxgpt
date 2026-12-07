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
    get_database_config,
    get_logger_config,
)


logger = logging.getLogger(__name__)

INSERT_SQL = """
INSERT INTO excel_kv_schema (
    tokens_hash,
    norm_field,
    composite_key,
    tokens,
    raw_keys,
    data_type,
    norm_source,
    description,
    updated_at
)
VALUES (
    %(tokens_hash)s,
    %(norm_field)s,
    %(composite_key)s,
    %(tokens)s,
    %(raw_keys)s,
    %(data_type)s,
    %(norm_source)s,
    %(description)s,
    NOW()
);
"""


def _ensure_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val if x is not None]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def parse_data_type(val: Any) -> str:
    if isinstance(val, str) and val.strip():
        return val.strip().lower()
    return "str"


def load_schema_rows(json_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw_items = payload.get("fields", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("Expected JSON list or dict with 'fields' list.")

    rows: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        tokens_hash = str(item.get("tokens_hash") or item.get("db_field_hash") or "").strip()
        norm_field = str(item.get("norm_field") or "").strip()
        if not tokens_hash or not norm_field:
            continue

        tokens = _ensure_list(item.get("tokens"))
        raw_keys = _ensure_list(item.get("raw_keys", item.get("raw_tokens", [])))
        norm_source = _ensure_list(item.get("norm_source"))
        composite_key = str(item.get("composite_key") or "_".join(tokens)).strip()

        rows.append(
            {
                "tokens_hash": tokens_hash,
                "norm_field": norm_field,
                "composite_key": composite_key,
                "tokens": Jsonb(tokens),
                "raw_keys": Jsonb(raw_keys),
                "data_type": parse_data_type(item.get("data_type")),
                "norm_source": Jsonb(norm_source),
                "description": str(item.get("description") or ""),
            }
        )

    return rows


def run_process(
    source_path: Path,
    store: bool = False
) -> int:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()

    rows = load_schema_rows(source_path)
    if not rows:
        logger.info("No schema rows found in %s", source_path)
        return 
    
    if store:
        with psycopg.connect(db_string) as conn:
            with conn.cursor() as cur:
                cur.executemany(INSERT_SQL, rows)
            conn.commit()

    logger.info("Loaded %d schema entries into excel_kv_schema from %s", len(rows), source_path)
    return len(rows)


def main() -> None:
    schema_path = XOUT_DIR / "excel" / "kv" / "schema.json"
    run_process(
        source_path=schema_path,
        store=True
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()