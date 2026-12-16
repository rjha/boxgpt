from __future__ import annotations
import hashlib
import json
import logging
from typing import Any
from pathlib import Path
import psycopg
from psycopg.types.json import Jsonb
from scripts.constants import XOUT_DIR
from scripts.lib.excel.keys import (
    resolve_source, 
    resolve_kv_file_name
)

from softmaxx.config import (
    AppConfig, 
    DatabaseConfig,
    get_logger_config, 
    get_database_config
)


logger = logging.getLogger("main." + __name__)

UPSERT_SQL = """
INSERT INTO excel_kv (record_hash, source_name, meta_data, fields)
VALUES (%(record_hash)s, %(source_name)s, %(meta_data)s, %(fields)s);
"""


def compute_fields_hash(header_info: str, fields: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "fields": fields,
            "header_info": header_info
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pack_record(raw_record: dict[str, Any], kv_file: Path) -> dict[str, Any]:
    raw_fields = raw_record.get("fields", {})
    norm_fields: dict[str, Any] = {}
    
    for k, val in raw_fields.items():
        key = str(k)
        norm_fields[key] = val

    kv_file_name = resolve_kv_file_name(kv_file=kv_file)
    meta_data = {
        "kv_file_name": kv_file_name,
        "row_idx": int(raw_record["row_idx"]),
    }

    header_info = json.dumps(meta_data, sort_keys=True, separators=(",", ":"), default=str)
    record_hash = compute_fields_hash(header_info, norm_fields)

    return {
        "record_hash": record_hash,
        "source_name": resolve_source(kv_file_name),
        "meta_data": meta_data,
        "fields": norm_fields,
    }


def load_records_from_file(file_path: Path) -> list[dict[str, Any]]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at root in {path}, got {type(payload).__name__}")

    records = payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError(f"Expected 'records' to be a list in {path}, got {type(records).__name__}")

    return records

def print_records(kv_file: Path) -> int:
    for rec in load_records_from_file(kv_file):
        norm = pack_record(rec, kv_file=kv_file)
        logger.info("\n[record] => ")
        logger.info(json.dumps(norm, sort_keys=True, default=str))


def load_records(db_string: str, kv_file: Path) -> int:
    rows: list[dict[str, Any]] = []
    for rec in load_records_from_file(kv_file):
        norm = pack_record(rec, kv_file=kv_file)
        rows.append(
            {
                **norm,
                "meta_data": Jsonb(norm["meta_data"]),
                "fields": Jsonb(norm["fields"]),
            }
        )

    with psycopg.connect(db_string) as conn:
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)
        conn.commit()
    return len(rows)


def run_process(
    source_dir: Path,
    verbose: bool = False,
    store: bool = True
) -> list[Path]:

    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri() 
    logger.info(db_string)
    # ignore files starting with underscore
    kv_files = sorted(source_dir.glob("[!_]*.json"))
    for kv_file in kv_files:
        logger.info(f"processing kv data file {kv_file}")
        if verbose:
            print_records(kv_file=kv_file)
        if store: 
            load_records(db_string, kv_file=kv_file)
       

def main():
    source_dir = XOUT_DIR / "excel" / "kv" / "log"
    run_process(
        source_dir=source_dir, 
        store=True,
        verbose=False
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()