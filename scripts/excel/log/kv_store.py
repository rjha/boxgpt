from __future__ import annotations
import hashlib
import json
from datetime import date, datetime, time, timedelta
from typing import Any
import psycopg
from psycopg.types.json import Jsonb
from softmaxx.util import to_snake_key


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


def load_records(conninfo: str, payload: dict[str, Any], source_name: str = "default") -> int:
    rows = []
    for rec in payload.get("records", []):
        norm = normalize_record(rec, source_name=source_name)
        rows.append(
            {
                **norm,
                "meta_data": Jsonb(norm["meta_data"]),
                "fields": Jsonb(norm["fields"]),
            }
        )

    with psycopg.connect(conninfo) as conn:
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)
        conn.commit()
    return len(rows)