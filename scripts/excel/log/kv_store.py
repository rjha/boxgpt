from __future__ import annotations
import hashlib
import json
import logging
from datetime import date, datetime, time, timedelta
from typing import Any
from pathlib import Path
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


logger = logging.getLogger("main." + __name__)

UPSERT_SQL = """
INSERT INTO plant_log_kv (record_hash, source_name, log_date, meta_data, fields)
VALUES (%(record_hash)s, %(source_name)s, %(log_date)s, %(meta_data)s, %(fields)s)
ON CONFLICT (record_hash) DO UPDATE SET
    source_name = EXCLUDED.source_name,
    log_date = EXCLUDED.log_date,
    meta_data = EXCLUDED.meta_data,
    fields = EXCLUDED.fields,
    loaded_at = NOW();
"""


def normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        s = " ".join(val.strip().split())
        return None if s == "" else s
    return val


def parse_hhmm_to_timedelta(val: Any, fallback_hours: Any = None) -> timedelta | None:
    if isinstance(val, str) and ":" in val.strip():
        parts = val.strip().split(":")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return timedelta(hours=int(parts[0]), minutes=int(parts[1]))
    if isinstance(fallback_hours, (int, float)):
        return timedelta(minutes=round(float(fallback_hours) * 60))
    return None


def parse_clock_time(val: Any) -> time | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(s, fmt).time()
        except ValueError:
            continue
    return None


def parse_dt_or_date(val: Any) -> datetime | date | None:
    if isinstance(val, datetime):
        return val
    if isinstance(val, date):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(s, fmt)
            return parsed.date() if fmt == "%Y-%m-%d" else parsed
        except ValueError:
            continue
    return None


def compute_fields_hash(source_name: str, fields: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "source_name": source_name,
            "fields": fields,
        },
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_record(raw_record: dict[str, Any], source_name: str = "default") -> dict[str, Any]:
    raw_fields = raw_record.get("fields", {})

    norm_fields: dict[str, Any] = {}
    parsed_dates: dict[str, str] = {}

    for k, v in raw_fields.items():
        key = to_snake_key(str(k))
        val = normalize_value(v)
        norm_fields[key] = val

        dt_val = parse_dt_or_date(val)
        if dt_val is not None:
            parsed_dates[key] = dt_val.isoformat()

    if parsed_dates:
        norm_fields["_parsed_dates"] = parsed_dates

    base_date_raw = parse_dt_or_date(norm_fields.get("posting_date"))
    log_date = base_date_raw.date() if isinstance(base_date_raw, datetime) else base_date_raw

    stop_clock = parse_clock_time(norm_fields.get("stop_time"))
    duration = parse_hhmm_to_timedelta(
        norm_fields.get("duration"),
        fallback_hours=norm_fields.get("stopage_hours") or norm_fields.get("stoppage_hours"),
    )

    if isinstance(log_date, date) and stop_clock is not None and duration is not None:
        start_dt = datetime.combine(log_date, stop_clock)
        end_dt = start_dt + duration
        norm_fields["computed_start_ts"] = start_dt.isoformat()
        norm_fields["computed_end_ts"] = end_dt.isoformat()

    meta_data: dict[str, Any] = {
        "record_id": str(raw_record["record_id"]).strip() if "record_id" in raw_record else None,
        "row_idx": int(raw_record["row_idx"]) if "row_idx" in raw_record else None,
    }

    record_hash = compute_fields_hash(source_name, norm_fields)
    return {
        "record_hash": record_hash,
        "source_name": source_name,
        "log_date": log_date,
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

def print_records(source_name:str, kv_file: Path) -> int:
    for rec in load_records_from_file(kv_file):
        norm = normalize_record(rec, source_name=source_name)
        logger.info("\n[record] => ")
        logger.info(json.dumps(norm, sort_keys=True, default=str))


def load_records(db_string: str, source_name:str, kv_file: Path) -> int:
    rows: list[dict[str, Any]] = []
    for rec in load_records_from_file(kv_file):
        norm = normalize_record(rec, source_name=source_name)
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
    source_name: str,
    verbose: bool = False,
    store: bool = True
) -> list[Path]:

    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri() 
    logger.info(db_string)
    # ignore files starting with underscore
    kv_files = sorted(source_dir.glob("[!_]*.json"))
    for kv_file in kv_files:
        logger.info(f"processing {source_name} kv data file {kv_file}")
        if verbose:
            print_records(source_name=source_name, kv_file=kv_file)
        if store: 
            load_records(db_string, source_name=source_name, kv_file=kv_file)
       

def main():
    source_dir = XOUT_DIR / "excel" / "kv"
    source_name = "RM_STOPPAGE"
    run_process(
        source_name=source_name, 
        source_dir=source_dir, 
        store=True,
        verbose=False
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()