from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from scripts.lib.excel import tide
from scripts.lib.excel.scrub import (
    LogRecord,
    PerformanceRecord,
    QualityRecord
)
from scripts.lib.excel.keys import KeyLexer


from softmaxx.config import (
    AppConfig,
    DatabaseConfig,
    get_database_config,
    get_logger_config,
)

logger = logging.getLogger(__name__)

INSERT_CLEAN_SQL = """
INSERT INTO excel_clean_kv (
    record_hash,
    raw_record_hash,
    source_name,
    meta_data,
    fields,
    norm_tokens,
    period_info,
    updated_at
)
VALUES (
    %(record_hash)s,
    %(raw_record_hash)s,
    %(source_name)s,
    %(meta_data)s,
    %(fields)s,
    %(norm_tokens)s,
    %(period_info)s,
    NOW()
);
"""


def load_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _to_db_params(enriched: dict[str, Any]) -> dict[str, Any]:
    period_info = enriched["period_info"]
    return {
        "record_hash": enriched["record_hash"],
        "raw_record_hash": enriched["raw_record_hash"],
        "source_name": enriched["source_name"],
        "meta_data": Jsonb(enriched["meta_data"]),
        "fields": Jsonb(enriched["fields"]),
        "norm_tokens": Jsonb(enriched["norm_tokens"]),
        "period_info": Jsonb(period_info) if period_info is not None else None,
    }

def _enrich_raw_row(
    raw_row: dict[str, Any],
    lexer: KeyLexer,
    schema_lookup: tide.SchemaLookup,
    config: dict[str, Any],
) -> dict[str, Any]:
    row_source = str(raw_row["source_name"]).upper()
    if row_source == "LOG":
        record = LogRecord(
            raw_row,
            lexer=lexer,
            schema_lookup=schema_lookup,
            config=config,
        )
    elif row_source == "PERFORMANCE":
        record = PerformanceRecord(
            raw_row,
            lexer=lexer,
            schema_lookup=schema_lookup,
            config=config,
        )
    elif row_source == "QUALITY":
        record = QualityRecord(
            raw_row,
            lexer=lexer,
            schema_lookup=schema_lookup,
            config=config,
        )
    else:
        raise ValueError(
            f"Unsupported source_name={row_source!r} (raw_record_hash={raw_row.get('record_hash')})"
        )

    return record.enrich()

def run_process(
    source_name: str | None,
    config_path: Path,
    db_string: str,
    dry_run: bool = False,
    verbose: bool = True,
) -> int:
    config = load_config(config_path=config_path)
    batch_size = int(config.get("batch_size", 500))

    lexer = KeyLexer(drop_fillers=False)
    select_sql = """
        SELECT record_hash, source_name, meta_data, fields
        FROM excel_kv
    """
    params: list[Any] = []
    if source_name:
        select_sql += " WHERE UPPER(source_name) = %s"
        params.append(source_name.upper())

    inserted = 0
    with psycopg.connect(db_string) as conn:
        schema_lookup = tide.load_schema_lookup(conn)
        with conn.cursor(row_factory=dict_row) as read_cur, conn.cursor() as write_cur:
            read_cur.execute(select_sql, params)
            batch: list[dict[str, Any]] = []
            for raw_row in read_cur:
                enriched = _enrich_raw_row(
                    raw_row,
                    lexer=lexer,
                    schema_lookup=schema_lookup,
                    config=config,
                )
                if dry_run and verbose:
                    logger.info("[clean_kv] %s", json.dumps(enriched, sort_keys=True, default=str))
                batch.append(_to_db_params(enriched))
                if len(batch) >= batch_size:
                    if not dry_run:
                        write_cur.executemany(INSERT_CLEAN_SQL, batch)
                    inserted += len(batch)
                    batch.clear()

            if batch:
                if not dry_run:
                    write_cur.executemany(INSERT_CLEAN_SQL, batch)
                inserted += len(batch)

        if not dry_run:
            conn.commit()

    if verbose:
        logger.info(
            "Scrubbed %d records (source_name=%s, dry_run=%s)",
            inserted,
            source_name or "ALL",
            dry_run,
        )
    return inserted


def main() -> None:
    config_path = Path(__file__).with_name("tide.json")
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_string = db_config.get_uri()
    run_process(
        source_name="LOG",
        config_path=config_path,
        db_string=db_string,
        dry_run=True,
        verbose=True,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
