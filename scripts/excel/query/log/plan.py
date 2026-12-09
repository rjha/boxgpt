from dataclasses import dataclass, field
from typing import Any
from scripts.excel.query.log.translator import FilterCondition, OrderBy, TranslatedQuery

ALLOWED_QUERY_TYPES = {"rows", "count"}
ALLOWED_DIRECTIONS = {"asc", "desc"}


@dataclass
class QueryPlan:
    record_type: str
    query_type: str
    scope_filter: dict[str, Any]
    filters: list[FilterCondition] = field(default_factory=list)
    order_by: OrderBy | None = None
    limit: int | None = None


def _normalize_order_by(order_by: OrderBy | None) -> OrderBy | None:
    if order_by is None:
        return None
    direction = order_by.direction.lower()
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Unsupported sort direction: {order_by.direction!r}")
    return OrderBy(
        field=order_by.field,
        direction=direction,
        container=order_by.container,
        field_type=order_by.field_type,
    )


def _normalize_limit(limit: int | None) -> int | None:
    if limit is None:
        return None
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError(f"Invalid limit: {limit!r}")
    return limit


def build_query_plan(translated: TranslatedQuery) -> QueryPlan:
    """Validate and normalize a TranslatedQuery into a target-neutral QueryPlan."""
    if translated.status != "accepted":
        raise ValueError(f"Cannot plan non-accepted query: {translated.status!r}")
    if translated.query_type not in ALLOWED_QUERY_TYPES:
        raise ValueError(f"Unsupported query_type: {translated.query_type!r}")

    return QueryPlan(
        record_type=translated.record_type,
        query_type=translated.query_type,
        scope_filter=translated.scope_filter,
        filters=list(translated.filters),
        order_by=_normalize_order_by(translated.order_by),
        limit=_normalize_limit(translated.limit),
    )