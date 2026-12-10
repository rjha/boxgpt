from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from scripts.plant.log.query.translator import(
    AggregationSpec, 
    FilterCondition, 
    OrderBy, 
    TranslatedQuery
)


_WEEKDAY_TO_ISODOW: dict[str, int] = {
    "monday": 1,
    "tuesday": 2,
    "wednesday": 3,
    "thursday": 4,
    "friday": 5,
    "saturday": 6,
    "sunday": 7,
}

_DEFAULT_ROW_COLUMNS: list[str] = [
    "asset_code",
    "posting_date",
    "start_time",
    "end_time",
    "stopage_hours",
    "duration",
    "dept_code",
    "resource",
    "type_of_stoppage",
    "reason_code",
    "reason_text",
    "remarks",
]


@dataclass
class PlannedFilter:
    field: str
    operator: str
    value: Any
    field_type: str
    kind: str = "column"  # "column" | "time_of_day" | "day_of_week"
    time_source_column: str | None = None
    isodow_values: list[int] | None = None


@dataclass
class PlannedAggregation:
    function: str
    field: str | None
    alias: str


@dataclass
class PlannedOrderBy:
    target: str
    direction: str
    is_alias: bool = False


@dataclass
class QueryPlan:
    table: str
    query_type: str
    select_columns: list[str] = field(default_factory=list)
    filters: list[PlannedFilter] = field(default_factory=list)
    group_by: list[str] = field(default_factory=list)
    aggregations: list[PlannedAggregation] = field(default_factory=list)
    order_by: PlannedOrderBy | None = None
    limit: int | None = None

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)


class QueryPlanner(Protocol):
    """Interface for turning a validated TranslatedQuery into an execution QueryPlan."""

    def build(self, translated: TranslatedQuery) -> QueryPlan: ...


def _load_catalog_columns(catalog_path: Path | None) -> set[str] | None:
    if catalog_path is None:
        return None
    data: dict[str, Any] = json.loads(catalog_path.read_text(encoding="utf-8"))
    fields = data.get("fields", data)
    if isinstance(fields, dict):
        return set(fields.keys())
    if isinstance(fields, list):
        return {item["name"] for item in fields if isinstance(item, dict) and "name" in item}
    return None


def _plan_filter(cond: FilterCondition, time_source_column: str) -> PlannedFilter:
    if cond.field == "time_of_day":
        return PlannedFilter(
            field=cond.field,
            operator=cond.operator,
            value=cond.value,
            field_type=cond.field_type,
            kind="time_of_day",
            time_source_column=time_source_column,
        )

    if cond.field == "posting_date" and cond.operator == "day_of_week":
        days = [cond.value] if isinstance(cond.value, str) else list(cond.value)
        isodows = [_WEEKDAY_TO_ISODOW[d.lower()] for d in days]
        return PlannedFilter(
            field=cond.field,
            operator=cond.operator,
            value=cond.value,
            field_type=cond.field_type,
            kind="day_of_week",
            isodow_values=isodows,
        )

    return PlannedFilter(
        field=cond.field,
        operator=cond.operator,
        value=cond.value,
        field_type=cond.field_type,
        kind="column",
    )


def _plan_aggregations(
    query_type: str,
    raw_aggs: list[AggregationSpec],
) -> list[PlannedAggregation]:
    if query_type == "count":
        if raw_aggs:
            spec = raw_aggs[0]
            alias = f"count_{spec.field}" if spec.field else "count"
            return [PlannedAggregation(function="count", field=spec.field, alias=alias)]
        return [PlannedAggregation(function="count", field=None, alias="count")]

    if query_type != "aggregate":
        return []

    planned: list[PlannedAggregation] = []
    seen_aliases: set[str] = set()
    for spec in raw_aggs:
        base_alias = f"{spec.function}_{spec.field}" if spec.field else spec.function
        alias = base_alias
        idx = 2
        while alias in seen_aliases:
            alias = f"{base_alias}_{idx}"
            idx += 1
        seen_aliases.add(alias)
        planned.append(
            PlannedAggregation(
                function=spec.function,
                field=spec.field,
                alias=alias,
            )
        )
    return planned


def _plan_order_by(
    raw_order: OrderBy | None,
    query_type: str,
    group_by: list[str],
    aggregations: list[PlannedAggregation],
) -> PlannedOrderBy | None:
    if raw_order is None:
        if query_type == "aggregate" and aggregations:
            return PlannedOrderBy(target=aggregations[0].alias, direction="desc", is_alias=True)
        return None

    agg_by_field = {agg.field: agg.alias for agg in aggregations if agg.field is not None}
    if query_type == "aggregate":
        if raw_order.field in agg_by_field:
            return PlannedOrderBy(
                target=agg_by_field[raw_order.field],
                direction=raw_order.direction,
                is_alias=True,
            )
        if raw_order.field in group_by:
            return PlannedOrderBy(
                target=raw_order.field,
                direction=raw_order.direction,
                is_alias=False,
            )
        raise ValueError(
            f"order_by field {raw_order.field!r} must be in group_by or aggregations for aggregate queries."
        )

    return PlannedOrderBy(
        target=raw_order.field,
        direction=raw_order.direction,
        is_alias=False,
    )


class PlantLogQueryPlanner:
    """Query planner tailored to plant_log stoppage records."""

    def __init__(
        self,
        catalog_path: Path | None = None,
        table: str = "plant_log",
        row_columns: list[str] | None = None,
        time_source_column: str = "start_time",
        default_row_limit: int = 100,
    ) -> None:
        self.catalog_path = catalog_path
        self.table = table
        self.row_columns = list(row_columns) if row_columns else list(_DEFAULT_ROW_COLUMNS)
        self.time_source_column = time_source_column
        self.default_row_limit = default_row_limit
        self._allowed_columns: set[str] | None = _load_catalog_columns(catalog_path)

    def build(self, translated: TranslatedQuery) -> QueryPlan:
        """Convert a validated TranslatedQuery into a normalized execution plan."""
        if translated.status != "accepted":
            raise ValueError(f"Cannot build plan for non-accepted query: {translated.reason!r}")
        if not translated.query_type:
            raise ValueError("Accepted TranslatedQuery is missing query_type.")

        query_type = translated.query_type
        filters = [
            _plan_filter(f, time_source_column=self.time_source_column)
            for f in translated.filters
        ]
        group_by = list(translated.group_by) if query_type == "aggregate" else []
        aggregations = _plan_aggregations(query_type, translated.aggregations)
        order_by = _plan_order_by(translated.order_by, query_type, group_by, aggregations)

        if query_type == "rows":
            select_columns = list(self.row_columns)
            if self._allowed_columns is not None:
                invalid = [col for col in select_columns if col not in self._allowed_columns]
                if invalid:
                    raise ValueError(f"Select columns not in plant_log catalog: {invalid}")
            limit = translated.limit if translated.limit is not None else self.default_row_limit
        elif query_type == "count":
            select_columns = []
            limit = None
        else:
            select_columns = list(group_by)
            limit = translated.limit if translated.limit is not None else self.default_row_limit

        return QueryPlan(
            table=self.table,
            query_type=query_type,
            select_columns=select_columns,
            filters=filters,
            group_by=group_by,
            aggregations=aggregations,
            order_by=order_by,
            limit=limit,
        )