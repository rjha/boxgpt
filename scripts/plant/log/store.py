from __future__ import annotations
import logging
from datetime import date, datetime
from typing import Any
import psycopg
from softmaxx.config import (
    AppConfig, 
    DatabaseConfig, 
    get_database_config, 
    get_logger_config
)


logger = logging.getLogger(__name__)

SELECT_CLEAN_LOG_SQL = """
SELECT
    raw_record_hash,
    meta_data,
    fields
FROM excel_clean_kv
WHERE source_name = %s
ORDER BY created_at
"""

INSERT_PLANT_LOG_SQL = """
INSERT INTO plant_log (
    raw_record_hash,
    kv_file_name,
    asset_code,
    row_idx,
    posting_date,
    start_time,
    end_time,
    duration,
    stopage_hours,
    dept_code,
    resource,
    reason_code,
    reason_text,
    type_of_stoppage,
    remarks,
    updated_at
)
VALUES (
    %(raw_record_hash)s,
    %(kv_file_name)s,
    %(asset_code)s,
    %(row_idx)s,
    %(posting_date)s,
    %(start_time)s,
    %(end_time)s,
    %(duration)s,
    %(stopage_hours)s,
    %(dept_code)s,
    %(resource)s,
    %(reason_code)s,
    %(reason_text)s,
    %(type_of_stoppage)s,
    %(remarks)s,
    NOW()
)
"""

# Tuple preserves prefix-check order so more specific prefixes (e.g., "mill_1_")
# are matched before broader ones (e.g., "mill_") without relying on dict ordering.
_ASSET_PREFIXES: tuple[tuple[str, str], ...] = (
    ("cm_", "CM"),
    ("vrm_", "VRM"),
    ("rm_", "RM"),
)


def _extract_asset_code(kv_file_name: Any) -> str | None:
    if not isinstance(kv_file_name, str) or not kv_file_name.strip():
        return None
    normalized = kv_file_name.strip().lower()
    for prefix, code in _ASSET_PREFIXES:
        if normalized.startswith(prefix):
            return code
    return None

def _parse_date(val: Any) -> date | None:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return datetime.fromisoformat(str(val)).date()


def _parse_dt(val: Any) -> datetime | None:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val
    return datetime.fromisoformat(str(val))


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _to_plant_log_row(raw_row: dict[str, Any]) -> dict[str, Any]:
    meta = raw_row.get("meta_data") if isinstance(raw_row.get("meta_data"), dict) else {}
    fields = raw_row.get("fields") if isinstance(raw_row.get("fields"), dict) else {}
    kv_file_name = meta.get("kv_file_name")

    return {
        "raw_record_hash": str(raw_row["raw_record_hash"]),
        "kv_file_name": kv_file_name,
        "asset_code": _extract_asset_code(kv_file_name),
        "row_idx": _parse_int(meta.get("row_idx")),
        "posting_date": _parse_date(fields.get("POSTING_DATE")),
        "start_time": _parse_dt(fields.get("computed_start_time")),
        "end_time": _parse_dt(fields.get("computed_end_time")),
        "duration": _parse_float(fields.get("DURATION")),
        "stopage_hours": _parse_float(fields.get("STOPAGE_HOURS")),
        "dept_code": fields.get("DEPT_CODE"),
        "resource": fields.get("RESOURCE"),
        "reason_code": fields.get("REASON_CODE"),
        "reason_text": fields.get("REASON_TEXT"),
        "type_of_stoppage": fields.get("TYPE_OF_STOPPAGE"),
        "remarks": fields.get("REMARKS"),
    }


def run_process(
    source_name: str,
    db_string: str,
    dry_run: bool = False,
    verbose: bool = True,
) -> int:
    target_source = (source_name or "LOG").upper()
    if target_source != "LOG":
        raise ValueError(f"plant_log loader only supports source_name='LOG', got {target_source!r}")

    rows_to_write: list[dict[str, Any]] = []
    with psycopg.connect(db_string) as conn:
        with conn.cursor() as cur:
            cur.execute(SELECT_CLEAN_LOG_SQL, (target_source,))
            columns = [desc.name for desc in cur.description or []]
            for raw_tuple in cur.fetchall():
                raw_dict = dict(zip(columns, raw_tuple))
                mapped = _to_plant_log_row(raw_dict)
                rows_to_write.append(mapped)
                if verbose:
                    logger.info("[plant_log] %s", mapped)

        if not dry_run and rows_to_write:
            with conn.cursor() as cur:
                cur.executemany(INSERT_PLANT_LOG_SQL, rows_to_write)
            conn.commit()

    logger.info(
        "Processed %d rows for source_name=%s (dry_run=%s)",
        len(rows_to_write),
        target_source,
        dry_run,
    )
    return len(rows_to_write)


def main() -> None:
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()
    run_process(
        source_name="LOG",
        db_string=db_string,
        dry_run=False,
        verbose=True,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()