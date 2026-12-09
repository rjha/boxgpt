from dataclasses import dataclass
from typing import Any, Protocol
from scripts.excel.query.log.plan import QueryPlan
from scripts.excel.query.log.translator import FilterCondition, OrderBy

ALLOWED_CONTAINERS = {"meta_data", "fields"}
ALLOWED_SCOPE_OPS = {"=": "=", "!=": "!=", "<>": "<>"}
SQL_DIRECTIONS = {"asc": "ASC", "desc": "DESC"}
COMPARISON_OPS = {
    "eq": "=",
    "neq": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


class SqlCompiler(Protocol):
    """Interface for query compilers across storage targets."""

    def compile(self, plan: QueryPlan) -> "BuiltSqlQuery":
        """Compile a normalized QueryPlan into parameterized SQL."""
        ...


def _format_sql_literal(value: Any) -> str:
    """Format a Python parameter value as a SQL literal for manual DB testing."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


@dataclass
class BuiltSqlQuery:
    sql: str
    params: list[Any]
    query_type: str
    target: str = "kv"

    def to_executable_sql(self) -> str:
        """Render SQL with inline literals for direct copy-paste testing in DB tools."""
        parts = self.sql.split("%s")
        if len(parts) - 1 != len(self.params):
            raise ValueError(
                f"Placeholder count ({len(parts) - 1}) does not match params count ({len(self.params)})."
            )

        rendered: list[str] = []
        for part, param in zip(parts, self.params):
            rendered.append(part)
            rendered.append(_format_sql_literal(param))
        rendered.append(parts[-1])

        executable = "".join(rendered).strip()
        return executable if executable.endswith(";") else f"{executable};"


class KeyValueCompiler:
    """SQL compiler targeting a JSONB key-value table (e.g., excel_clean_kv)."""

    def __init__(self, table_name: str = "excel_clean_kv") -> None:
        self.table_name = self._validate_table_name(table_name)

    def _validate_table_name(self, table_name: str) -> str:
        if not isinstance(table_name, str) or not table_name.replace("_", "").isalnum():
            raise ValueError(f"Invalid table name: {table_name!r}")
        return table_name

    def _text_expr(self, container: str, field_name: str) -> str:
        if container not in ALLOWED_CONTAINERS:
            raise ValueError(f"Unsupported KV container: {container!r}")
        return f"({container}->>'{field_name}')"

    def _typed_expr(self, cond_or_order: FilterCondition | OrderBy) -> str:
        base_expr = self._text_expr(cond_or_order.container, cond_or_order.field)
        ftype = cond_or_order.field_type
        if ftype == "int":
            return f"NULLIF({base_expr}, '')::bigint"
        if ftype in ("float", "number"):
            return f"NULLIF({base_expr}, '')::double precision"
        if ftype == "date":
            return f"NULLIF({base_expr}, '')::date"
        if ftype == "time":
            return f"NULLIF({base_expr}, '')::time"
        if ftype == "timestamp":
            return f"NULLIF({base_expr}, '')::timestamp"
        return base_expr

    def _compile_scope(self, scope_filter: dict[str, Any], params: list[Any]) -> str:
        column = scope_filter.get("column")
        op = scope_filter.get("operator")
        value = scope_filter.get("value")

        if not isinstance(column, str) or not column.isidentifier():
            raise ValueError(f"Invalid scope column: {column!r}")
        if op not in ALLOWED_SCOPE_OPS:
            raise ValueError(f"Unsupported scope operator: {op!r}")

        params.append(value)
        return f"{column} {ALLOWED_SCOPE_OPS[op]} %s"

    def _compile_filter(self, cond: FilterCondition, params: list[Any]) -> str:
        if cond.operator == "contains":
            expr = self._text_expr(cond.container, cond.field)
            params.append(f"%{cond.value}%")
            return f"{expr} ILIKE %s"

        expr = self._typed_expr(cond)

        if cond.operator == "between":
            if not isinstance(cond.value, list) or len(cond.value) != 2:
                raise ValueError(f"between requires 2 values, got {cond.value!r}")
            params.append(cond.value[0])
            params.append(cond.value[1])
            return f"{expr} BETWEEN %s AND %s"

        sql_op = COMPARISON_OPS.get(cond.operator)
        if not sql_op:
            raise ValueError(f"Unsupported filter operator: {cond.operator!r}")

        params.append(cond.value)
        return f"{expr} {sql_op} %s"

    def _compile_order_by(self, order_by: OrderBy | None) -> str:
        if order_by is None:
            return ""
        expr = self._typed_expr(order_by)
        direction = SQL_DIRECTIONS[order_by.direction]
        return f" ORDER BY {expr} {direction} NULLS LAST"

    def _compile_limit(self, limit: int | None, params: list[Any]) -> str:
        if limit is None:
            return ""
        params.append(limit)
        return " LIMIT %s"

    def compile(self, plan: QueryPlan) -> BuiltSqlQuery:
        params: list[Any] = []
        predicates = [self._compile_scope(plan.scope_filter, params)]
        for cond in plan.filters:
            predicates.append(self._compile_filter(cond, params))

        where_sql = " WHERE " + " AND ".join(predicates)

        if plan.query_type == "count":
            sql = f"SELECT COUNT(*) AS row_count FROM {self.table_name}{where_sql}"
            return BuiltSqlQuery(sql=sql, params=params, query_type="count", target="kv")

        order_sql = self._compile_order_by(plan.order_by)
        limit_sql = self._compile_limit(plan.limit, params)
        sql = f"SELECT * FROM {self.table_name}{where_sql}{order_sql}{limit_sql}"
        return BuiltSqlQuery(sql=sql, params=params, query_type="rows", target="kv")