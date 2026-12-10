from __future__ import annotations
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from softmaxx.boxgpt.client.llm import DigitalOceanClient
from softmaxx.config import AppConfig
from softmaxx.trace import Trace


_client: DigitalOceanClient | None = None


class QueryTranslator(Protocol):
    """Interface for translating natural-language queries into TranslatedQuery."""

    def translate(self, user_query: str, verbose: bool = False) -> "TranslatedQuery":
        ...

    def parse_response(self, raw_response: str) -> "TranslatedQuery":
        ...


@dataclass
class FilterCondition:
    field: str
    operator: str
    value: Any
    field_type: str
    container: str | None = None


@dataclass
class OrderBy:
    field: str
    direction: str
    field_type: str
    container: str | None = None


@dataclass
class AggregationSpec:
    function: str
    field: str | None = None
    container: str | None = None


@dataclass
class TranslatedQuery:
    status: str
    confidence: float
    record_type: str
    scope_filter: dict[str, Any] | None = None
    query_type: str | None = None
    filters: list[FilterCondition] = field(default_factory=list)
    group_by: list[str] = field(default_factory=list)
    aggregations: list[AggregationSpec] = field(default_factory=list)
    order_by: OrderBy | None = None
    limit: int | None = None
    reason: str | None = None

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)


def get_llm_client() -> DigitalOceanClient:
    """Lazily create DigitalOceanClient once after AppConfig is initialized."""
    global _client
    if _client is None:
        api_keys = AppConfig.get("api_keys")
        _client = DigitalOceanClient(api_key=api_keys["DO_INFERENCE_KEY"])
    return _client


def load_json_file(path: Path) -> dict[str, Any]:
    """Read and parse a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def parse_json_payload(raw_response: str) -> dict[str, Any]:
    """Extract and parse JSON object from a raw LLM response string."""
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if match:
            cleaned = match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse LLM JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Parsed LLM payload must be a JSON object.")
    return parsed


def is_valid_filter_value(value: Any, operator: str, field_type: str) -> bool:
    if operator == "between":
        if not isinstance(value, list) or len(value) != 2:
            return False
        return is_valid_filter_value(value[0], "eq", field_type) and is_valid_filter_value(
            value[1], "eq", field_type
        )

    if operator == "in":
        if not isinstance(value, list) or len(value) == 0:
            return False
        return all(is_valid_filter_value(item, "eq", field_type) for item in value)

    if field_type in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if field_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


class CatalogTranslator:
    """Shared catalog- and constraint-driven translator."""

    def __init__(
        self,
        model: str,
        prompt_path: Path,
        catalog_path: Path,
        constraints_path: Path,
        container_key: str | None = "container",
        default_container: str | None = None,
    ) -> None:
        self.model = model
        self.prompt_path = prompt_path
        self.catalog_path = catalog_path
        self.constraints_path = constraints_path
        self.container_key = container_key
        self.default_container = default_container

        self.catalog = self._index_catalog(load_json_file(catalog_path))
        self.constraints = load_json_file(constraints_path)

    def _index_catalog(self, catalog_raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_type": catalog_raw["record_type"],
            "scope_filter": catalog_raw.get("scope_filter"),
            "fields_by_name": {item["name"]: item for item in catalog_raw.get("fields", [])},
        }

    def _resolve_container(self, field_meta: dict[str, Any]) -> str | None:
        if self.container_key:
            val = field_meta.get(self.container_key)
            if val is not None:
                return val
        return self.default_container

    def _rejected(self, confidence_val: float, reason: str) -> TranslatedQuery:
        return TranslatedQuery(
            status="rejected",
            confidence=confidence_val,
            record_type=self.catalog["record_type"],
            scope_filter=self.catalog["scope_filter"],
            reason=reason,
        )

    def _accepted(
        self,
        confidence_val: float,
        query_type: str,
        filters: list[FilterCondition],
        group_by: list[str],
        aggregations: list[AggregationSpec],
        order_by: OrderBy | None,
        limit: int | None,
    ) -> TranslatedQuery:
        return TranslatedQuery(
            status="accepted",
            confidence=confidence_val,
            record_type=self.catalog["record_type"],
            scope_filter=self.catalog["scope_filter"],
            query_type=query_type,
            filters=filters,
            group_by=group_by,
            aggregations=aggregations,
            order_by=order_by,
            limit=limit,
        )

    def _validate_filter(
        self,
        raw_filter: Any,
        fields_by_name: dict[str, Any],
        allowed_operators: set[str],
    ) -> FilterCondition:
        if not isinstance(raw_filter, dict):
            raise ValueError("Each filter must be an object.")

        field_name = raw_filter.get("field")
        operator = raw_filter.get("operator")
        value = raw_filter.get("value")

        if field_name not in fields_by_name:
            raise ValueError(f"Unknown field {field_name!r}.")
        if operator not in allowed_operators:
            raise ValueError(f"Operator {operator!r} is not allowed.")

        field_meta = fields_by_name[field_name]
        field_type = field_meta["type"]
        if not is_valid_filter_value(value, operator, field_type):
            raise ValueError(f"Invalid value {value!r} for {field_name!r} ({field_type}).")

        return FilterCondition(
            field=field_name,
            operator=operator,
            value=value,
            field_type=field_type,
            container=self._resolve_container(field_meta),
        )

    def _validate_group_by(
        self,
        raw_group_by: Any,
        fields_by_name: dict[str, Any],
    ) -> list[str]:
        if raw_group_by is None:
            return []
        if not isinstance(raw_group_by, list):
            raise ValueError("group_by must be a list or null.")

        validated: list[str] = []
        for field_name in raw_group_by:
            if not isinstance(field_name, str) or field_name not in fields_by_name:
                raise ValueError(f"Invalid group_by field {field_name!r}.")
            validated.append(field_name)
        return validated

    def _validate_aggregations(
        self,
        raw_aggregations: Any,
        fields_by_name: dict[str, Any],
        allowed_aggregations: set[str],
    ) -> list[AggregationSpec]:
        if raw_aggregations is None:
            return []
        if not isinstance(raw_aggregations, list):
            raise ValueError("aggregations must be a list or null.")

        specs: list[AggregationSpec] = []
        for item in raw_aggregations:
            if not isinstance(item, dict):
                raise ValueError("Each aggregation must be an object.")

            func = item.get("function")
            if not isinstance(func, str) or func not in allowed_aggregations:
                raise ValueError(f"Invalid aggregation function {func!r}.")

            field_name = item.get("field")
            if func == "count" and field_name is None:
                specs.append(AggregationSpec(function=func, field=None, container=None))
                continue

            if not isinstance(field_name, str) or field_name not in fields_by_name:
                raise ValueError(f"Invalid aggregation field {field_name!r} for function {func!r}.")

            field_meta = fields_by_name[field_name]
            specs.append(
                AggregationSpec(
                    function=func,
                    field=field_name,
                    container=self._resolve_container(field_meta),
                )
            )
        return specs

    def _validate_order_by(
        self,
        raw_order: Any,
        fields_by_name: dict[str, Any],
        allowed_directions: set[str],
    ) -> OrderBy | None:
        if raw_order is None:
            return None
        if not isinstance(raw_order, dict):
            raise ValueError("order_by must be an object or null.")

        field_name = raw_order.get("field")
        direction = raw_order.get("direction")

        if field_name not in fields_by_name:
            raise ValueError(f"Invalid order_by field {field_name!r}.")
        if direction not in allowed_directions:
            raise ValueError(f"Invalid order_by direction {direction!r}.")

        field_meta = fields_by_name[field_name]
        return OrderBy(
            field=field_name,
            direction=direction,
            field_type=field_meta["type"],
            container=self._resolve_container(field_meta),
        )

    def fetch_llm_response(self, user_query: str, verbose: bool = False) -> str:
        logger = logging.getLogger("main." + __name__)
        trace = Trace(logger, enabled=verbose)
        system_prompt = self.prompt_path.read_text(encoding="utf-8")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        try:
            response = get_llm_client().chat_stream(
                model=self.model,
                llm_messages=messages,
                temperature=0,
                verbose=verbose,
            )
        except Exception as exc:
            logger.error("LLM call failed for query=%r: %s", user_query, exc)
            raise

        if not isinstance(response, str) or not response.strip():
            raise RuntimeError("LLM returned an empty response.")

        trace.log(f"LLM response: {response}")
        return response

    def parse_response(self, raw_response: str) -> TranslatedQuery:
        allowed_operators = set(self.constraints["allowed_operators"])
        allowed_query_types = set(self.constraints["allowed_query_types"])
        allowed_aggregations = set(self.constraints.get("allowed_aggregations", []))
        allowed_directions = set(self.constraints["allowed_directions"])
        max_limit = int(self.constraints["max_limit"])
        default_limit = self.constraints.get("default_limit")
        min_confidence = float(self.constraints["default_min_confidence"])

        payload = parse_json_payload(raw_response)

        status = payload.get("status")
        if status not in ("accepted", "rejected"):
            raise ValueError(f"Invalid status: {status!r}")

        confidence = payload.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise ValueError(f"Invalid confidence: {confidence!r}")
        confidence_val = float(confidence)

        if status == "rejected" or confidence_val < min_confidence:
            reason = payload.get("reason") or f"Confidence {confidence_val:.2f} below {min_confidence:.2f}."
            return self._rejected(confidence_val=confidence_val, reason=reason)

        query_type = payload.get("query_type")
        if query_type not in allowed_query_types:
            raise ValueError(f"Invalid query_type: {query_type!r}")

        raw_filters = payload.get("filters", [])
        if not isinstance(raw_filters, list):
            raise ValueError("filters must be a list.")

        fields_by_name = self.catalog["fields_by_name"]
        filters = [
            self._validate_filter(item, fields_by_name, allowed_operators)
            for item in raw_filters
        ]
        group_by = self._validate_group_by(payload.get("group_by"), fields_by_name)
        aggregations = self._validate_aggregations(
            payload.get("aggregations"), fields_by_name, allowed_aggregations
        )
        if query_type == "aggregate" and not aggregations:
            raise ValueError("Aggregate query_type requires non-empty aggregations.")

        order_by = self._validate_order_by(payload.get("order_by"), fields_by_name, allowed_directions)

        limit = payload.get("limit")
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
                raise ValueError(f"Invalid limit: {limit!r}")
            limit = min(limit, max_limit)
        elif default_limit is not None:
            limit = min(int(default_limit), max_limit)

        return self._accepted(
            confidence_val=confidence_val,
            query_type=query_type,
            filters=filters,
            group_by=group_by,
            aggregations=aggregations,
            order_by=order_by,
            limit=limit,
        )

    def translate(self, user_query: str, verbose: bool = False) -> TranslatedQuery:
        raw_response = self.fetch_llm_response(user_query=user_query, verbose=verbose)
        return self.parse_response(raw_response)


class PlantLogQueryTranslator(CatalogTranslator):
    """plant_log-specific translator targeting typed columns without KV containers."""

    _VIRTUAL_FILTER_TYPES: dict[str, str] = {
        "time_of_day": "time",
    }
    _WEEKDAYS: set[str] = {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }

    def __init__(
        self,
        model: str,
        prompt_path: Path,
        catalog_path: Path,
        constraints_path: Path,
    ) -> None:
        super().__init__(
            model=model,
            prompt_path=prompt_path,
            catalog_path=catalog_path,
            constraints_path=constraints_path,
            container_key=None,
            default_container=None,
        )

    def _validate_filter(
        self,
        raw_filter: Any,
        fields_by_name: dict[str, Any],
        allowed_operators: set[str],
    ) -> FilterCondition:
        if not isinstance(raw_filter, dict):
            raise ValueError("Each filter must be an object.")

        field_name = raw_filter.get("field")
        operator = raw_filter.get("operator")
        value = raw_filter.get("value")

        if field_name in self._VIRTUAL_FILTER_TYPES:
            field_type = self._VIRTUAL_FILTER_TYPES[field_name]
            if operator not in allowed_operators:
                raise ValueError(f"Operator {operator!r} is not allowed.")
            if not is_valid_filter_value(value, operator, field_type):
                raise ValueError(f"Invalid value {value!r} for {field_name!r} ({field_type}).")
            return FilterCondition(
                field=field_name,
                operator=operator,
                value=value,
                field_type=field_type,
                container=None,
            )

        if field_name == "posting_date" and operator == "day_of_week":
            days = [value] if isinstance(value, str) else value
            if (
                not isinstance(days, list)
                or len(days) == 0
                or not all(isinstance(d, str) and d.lower() in self._WEEKDAYS for d in days)
            ):
                raise ValueError(f"Invalid day_of_week value {value!r} for posting_date.")
            normalized = [d.lower() for d in days]
            return FilterCondition(
                field="posting_date",
                operator="day_of_week",
                value=normalized[0] if isinstance(value, str) else normalized,
                field_type="date",
                container=None,
            )

        condition = super()._validate_filter(raw_filter, fields_by_name, allowed_operators)
        if condition.field == "asset_code":
            if isinstance(condition.value, str):
                condition.value = condition.value.upper()
            elif isinstance(condition.value, list):
                condition.value = [
                    v.upper() if isinstance(v, str) else v for v in condition.value
                ]
        return condition