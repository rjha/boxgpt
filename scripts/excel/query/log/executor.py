import logging
from dataclasses import dataclass
from typing import Any
import psycopg
from psycopg.rows import dict_row


logger = logging.getLogger("main." + __name__)


@dataclass
class ExecutionResult:
    query_type: str
    rows: list[dict[str, Any]]
    row_count: int


def execute_sql(
    sql: str,
    params: list[Any],
    db_uri: str,
    query_type: str = "rows",
) -> ExecutionResult:
    """Execute parameterized PostgreSQL SQL and return structured rows."""
    
    try:
        with psycopg.connect(db_uri, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                fetched = [dict(row) for row in cur.fetchall()]
    except Exception as exc:
        logger.error("SQL execution failed: %s | params=%r", exc, params)
        raise

    return ExecutionResult(
        query_type=query_type,
        rows=fetched,
        row_count=len(fetched),
    )