from __future__ import annotations
import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any
import psycopg
from psycopg.types.json import Jsonb
from softmaxx.util import to_snake_key
from scripts.constants import XOUT_DIR
from softmaxx.config import (
    AppConfig, 
    DatabaseConfig,
    get_logger_config, 
    get_database_config
)


logger = logging.getLogger(__name__)

UPSERT_SQL = """
INSERT INTO plant_log_kv (record_hash, source_name, log_date, meta_data, fields)
VALUES (%(record_hash)s, %(source_name)s, %(log_date)s, %(meta_data)s, %(fields)s);
"""



def parse_timestamp(val: Any) -> datetime | None:
    if isinstance(val, datetime):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
    return None


def resolve_kv_file_name(kv_file: Path) -> str:
    name = kv_file.name
    source_name = name[: -len(".kv.json")] if name.endswith(".kv.json") else kv_file.stem
    return source_name
    

def compute_grid_record_hash(
    col_key_norm: str,
    row_key_norm: str,
    header_info: str,
    record_timestamp: str | None,
) -> str:
    payload = json.dumps(
        {
            "col_key": col_key_norm,
            "row_key": row_key_norm,
            "header_info": header_info,
            "record_timestamp": record_timestamp,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_grid_item(
    item: dict[str, Any],
    kv_file_name: str,
    sheet_name: str,
    top_report_ts: str | None,
) -> dict[str, Any]:
    row_key_norm = to_snake_key(item.get("row_key"))
    col_key_norm = to_snake_key(item.get("col_key"))

    rec_ts_raw = item.get("report_timestamp") or top_report_ts
    rec_dt = parse_timestamp(rec_ts_raw)
    top_dt = parse_timestamp(top_report_ts)

    record_ts_str = rec_dt.isoformat() if rec_dt else (str(rec_ts_raw).strip() if rec_ts_raw else None)
    top_report_ts_str = top_dt.isoformat() if top_dt else (str(top_report_ts).strip() if top_report_ts else None)

    effective_dt = rec_dt or top_dt
    log_date: date | None = effective_dt.date() if effective_dt else None

    meta_data = {
        "panel_id": item.get("panel_id"),
        "row_idx": item.get("row_idx"),
        "kv_file_name": kv_file_name,
        "sheet_name": sheet_name,
        "sheet_timestamp": top_report_ts_str,
    }

    fields = {
        "row_key": row_key_norm,
        "col_key": col_key_norm,
        "raw_row_key": item.get("row_key"),
        "raw_col_key": item.get("col_key"),
        "value": item.get("value"),
        "unit": item.get("unit"),
        "record_timestamp": record_ts_str,
        "sheet_timestamp": top_report_ts_str,
    }

    header_info = json.dumps(meta_data, sort_keys=True, separators=(",", ":"), default=str)
    record_hash = compute_grid_record_hash(
        col_key_norm=col_key_norm,
        row_key_norm=row_key_norm,
        record_timestamp=record_ts_str,
        header_info=header_info
    )

    return {
        "record_hash": record_hash,
        "source_name": kv_file_name,
        "log_date": log_date,
        "meta_data": meta_data,
        "fields": fields,
    }


def parse_grid_file(kv_file: Path) -> tuple[str, list[dict[str, Any]]]:
    with kv_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    kv_file_name = resolve_kv_file_name(kv_file=kv_file)
    sheet_name = data.get("sheet_name", "sheet01")
    top_report_ts = data.get("report_timestamp")
    items = data.get("items", [])

    normalized = [
        normalize_grid_item(
            item=item,
            kv_file_name=kv_file_name,
            sheet_name=sheet_name,
            top_report_ts=top_report_ts,
        )

        for item in items
    ]

    return kv_file_name, normalized


def print_records(kv_file: Path) -> None:
    kv_file_name, rows = parse_grid_file(kv_file)
    for row in rows:
        row_dump = json.dumps(
            {
                **row,
                "log_date": row["log_date"].isoformat() if row["log_date"] else None,
                "kv_file_name": kv_file_name
            },
            sort_keys=True,
        )
        
        logger.info("\n[record] => ")
        logger.info(row_dump)


def load_records(db_string: str, kv_file: Path) -> int:
    kv_file_name, rows = parse_grid_file(kv_file)
    db_rows = [
        {
            **row,
            "meta_data": Jsonb(row["meta_data"]),
            "fields": Jsonb(row["fields"]),
        }
        for row in rows
    ]

    with psycopg.connect(db_string) as conn:
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, db_rows)
        conn.commit()
    logger.info("Loaded %d grid records from %s (source=%s)", len(db_rows), kv_file.name)
    return len(db_rows)


def run_process(
    source_dir: Path,
    verbose: bool = False,
    store: bool = True,
) -> list[Path]:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()
    logger.info(db_string)

    kv_files = sorted(source_dir.glob("[!_]*.json"))
    processed_files: list[Path] = []

    for kv_file in kv_files:
        logger.info(f"processing kv data file {kv_file}")
        if verbose:
            print_records(kv_file=kv_file)
        if store:
            load_records(db_string, kv_file=kv_file)
        processed_files.append(kv_file)

    return processed_files


def main():
    source_dir = XOUT_DIR / "excel" / "kv"
    run_process(
        source_dir=source_dir, 
        store=False,
        verbose=True
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()