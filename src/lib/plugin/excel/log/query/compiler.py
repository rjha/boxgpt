from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any
from plugin.excel.log.query.planner import PlannedAggregation, PlannedFilter, QueryPlan


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_ALLOWED_AGG_FUNCTIONS: dict[str, str] = {
    "count": "COUNT",
    "sum": "SUM",
    "avg": "AVG",
    "min": "MIN",
    "max": "MAX",
}

_COMPARISON_OPS: dict[str, str] = {
    "eq": "=",
    "ne": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


def _quote_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def _format_sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_format_sql_literal(v) for v in value)
        return f"ARRAY[{inner}]"
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _compile_agg_expr(agg: PlannedAggregation) -> str:
    fn = _ALLOWED_AGG_FUNCTIONS.get(agg.function.lower())
    if fn is None:
        raise ValueError(f"Unsupported aggregation function: {agg.function!r}")
    alias = _quote_ident(agg.alias)
    if agg.field is None:
        if fn != "COUNT":
            raise ValueError(f"Aggregation {fn!r} requires a field name.")
        return f"COUNT(*) AS {alias}"
    col = _quote_ident(agg.field)
    return f"{fn}({col}) AS {alias}"


def _compile_column_filter(flt: PlannedFilter, params: list[Any]) -> str:
    col = _quote_ident(flt.field)
    op = flt.operator

    if op in _COMPARISON_OPS:
        params.append(flt.value)
        return f"{col} {_COMPARISON_OPS[op]} %s"

    if op == "contains":
        params.append(f"%{flt.value}%")
        return f"{col} ILIKE %s"

    if op == "in":
        if not isinstance(flt.value, list) or len(flt.value) == 0:
            raise ValueError(f"'in' filter on {flt.field!r} requires a non-empty list.")
        params.append(flt.value)
        return f"{col} = ANY(%s)"

    if op == "between":
        if not isinstance(flt.value, list) or len(flt.value) != 2:
            raise ValueError(f"'between' filter on {flt.field!r} requires a 2-element list.")
        params.extend([flt.value[0], flt.value[1]])
        return f"{col} BETWEEN %s AND %s"

    raise ValueError(f"Unsupported filter operator {op!r} on column {flt.field!r}.")


def _compile_time_of_day_filter(
    flt: PlannedFilter,
    params: list[Any],
    default_time_source: str,
) -> str:
    source_col = flt.time_source_column or default_time_source
    expr = f"({_quote_ident(source_col)}::time)"
    op = flt.operator

    if op in _COMPARISON_OPS:
        params.append(flt.value)
        return f"{expr} {_COMPARISON_OPS[op]} %s::time"

    if op == "between":
        if not isinstance(flt.value, list) or len(flt.value) != 2:
            raise ValueError("'time_of_day' with 'between' requires a 2-element list.")
        params.extend([flt.value[0], flt.value[1]])
        return f"{expr} BETWEEN %s::time AND %s::time"

    raise ValueError(f"Unsupported operator {op!r} for time_of_day filter.")


def _compile_day_of_week_filter(flt: PlannedFilter, params: list[Any]) -> str:
    col = _quote_ident(flt.field)
    dows = flt.isodow_values
    if not dows:
        raise ValueError("day_of_week filter is missing resolved ISO day-of-week values.")
    params.append(dows)
    return f"EXTRACT(ISODOW FROM {col})::int = ANY(%s)"


@dataclass
class CompiledSQL:
    sql: str
    params: list[Any]
    query_type: str

    def to_executable_sql(self) -> str:
        """Render a debug/copy-paste SQL string with inline literals (for inspection only)."""
        rendered = self.sql
        for param in self.params:
            rendered = rendered.replace("%s", _format_sql_literal(param), 1)
        return f"{rendered};"


class SQLCompiler:
    """Compiles a QueryPlan into parameterized PostgreSQL SQL for psycopg."""

    def __init__(self, default_time_source_column: str = "start_time") -> None:
        self.default_time_source_column = default_time_source_column

    def compile(self, plan: QueryPlan) -> CompiledSQL:
        table_sql = _quote_ident(plan.table)
        params: list[Any] = []

        if plan.query_type == "rows":
            if not plan.select_columns:
                raise ValueError("Row query plan has no select_columns.")
            select_sql = ", ".join(_quote_ident(c) for c in plan.select_columns)
        elif plan.query_type == "count":
            agg = (
                plan.aggregations[0]
                if plan.aggregations
                else PlannedAggregation("count", None, "count")
            )
            select_sql = _compile_agg_expr(agg)
        elif plan.query_type == "aggregate":
            parts = [_quote_ident(c) for c in plan.group_by]
            parts.extend(_compile_agg_expr(a) for a in plan.aggregations)
            if not parts:
                raise ValueError("Aggregate query plan has no group_by or aggregations.")
            select_sql = ", ".join(parts)
        else:
            raise ValueError(f"Unsupported query_type in plan: {plan.query_type!r}")

        where_clauses: list[str] = []
        for flt in plan.filters:
            if flt.kind == "time_of_day":
                where_clauses.append(
                    _compile_time_of_day_filter(
                        flt,
                        params,
                        default_time_source=self.default_time_source_column,
                    )
                )
            elif flt.kind == "day_of_week":
                where_clauses.append(_compile_day_of_week_filter(flt, params))
            else:
                where_clauses.append(_compile_column_filter(flt, params))

        sql = f"SELECT {select_sql} FROM {table_sql}"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)

        if plan.query_type == "aggregate" and plan.group_by:
            sql += " GROUP BY " + ", ".join(_quote_ident(c) for c in plan.group_by)

        if plan.order_by is not None:
            direction = "DESC" if plan.order_by.direction.lower() == "desc" else "ASC"
            target_sql = _quote_ident(plan.order_by.target)
            sql += f" ORDER BY {target_sql} {direction}"

        if plan.limit is not None:
            if not isinstance(plan.limit, int) or plan.limit <= 0:
                raise ValueError(f"Invalid limit in plan: {plan.limit!r}")
            sql += f" LIMIT {plan.limit}"

        return CompiledSQL(sql=sql, params=params, query_type=plan.query_type)