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


class SQLExecutor:
    """Executes parameterized PostgreSQL SQL statements via psycopg."""

    def __init__(self, db_uri: str) -> None:
        self.db_uri = db_uri

    def execute(
        self,
        sql: str,
        params: list[Any] | None = None,
        query_type: str = "rows",
    ) -> ExecutionResult:
        bound_params = params if params is not None else []
        try:
            with psycopg.connect(self.db_uri, row_factory=dict_row) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, bound_params)
                    fetched = (
                        [dict(row) for row in cur.fetchall()]
                        if cur.description is not None
                        else []
                    )
        except Exception as exc:
            logger.error("SQL execution failed: %s | params=%r", exc, bound_params)
            raise

        return ExecutionResult(
            query_type=query_type,
            rows=fetched,
            row_count=len(fetched),
        )