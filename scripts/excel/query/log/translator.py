import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from softmaxx.trace import Trace
from softmaxx.boxgpt.client.llm import DigitalOceanClient
from softmaxx.config import AppConfig


logger = logging.getLogger("main." + __name__)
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
class TranslatedQuery:
    status: str
    confidence: float
    record_type: str
    scope_filter: dict[str, Any]
    query_type: str | None = None
    filters: list[FilterCondition] = field(default_factory=list)
    order_by: OrderBy | None = None
    limit: int | None = None
    reason: str | None = None

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)


def _get_client() -> DigitalOceanClient:
    """Lazily create DigitalOceanClient once after AppConfig is initialized."""
    global _client
    if _client is None:
        api_keys = AppConfig.get("api_keys")
        _client = DigitalOceanClient(api_key=api_keys["DO_INFERENCE_KEY"])
    return _client


def _load_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_json_payload(raw_response: str) -> dict[str, Any]:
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


def _is_valid_value(value: Any, operator: str, field_type: str) -> bool:
    if operator == "between":
        if not isinstance(value, list) or len(value) != 2:
            return False
        return _is_valid_value(value[0], "eq", field_type) and _is_valid_value(value[1], "eq", field_type)

    if field_type in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if field_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


class CatalogTranslator:
    """Catalog- and constraint-driven translator; container metadata is parameterized."""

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

        self.catalog = self._index_catalog(_load_json(catalog_path))
        self.constraints = _load_json(constraints_path)

    def _index_catalog(self, catalog_raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_type": catalog_raw["record_type"],
            "scope_filter": catalog_raw["scope_filter"],
            "fields_by_name": {item["name"]: item for item in catalog_raw.get("fields", [])},
        }

    def _resolve_container(self, field_meta: dict[str, Any]) -> str | None:
        if self.container_key:
            val = field_meta.get(self.container_key)
            if val is not None:
                return val
        return self.default_container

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
        if not _is_valid_value(value, operator, field_type):
            raise ValueError(f"Invalid value {value!r} for {field_name!r} ({field_type}).")

        return FilterCondition(
            field=field_name,
            operator=operator,
            value=value,
            field_type=field_type,
            container=self._resolve_container(field_meta),
        )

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
        trace = Trace(logger, enabled=verbose)
        system_prompt = self.prompt_path.read_text(encoding="utf-8")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        try:
            response = _get_client().chat_stream(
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
        allowed_directions = set(self.constraints["allowed_directions"])
        max_limit = int(self.constraints["max_limit"])
        min_confidence = float(self.constraints["default_min_confidence"])

        payload = _parse_json_payload(raw_response)

        status = payload.get("status")
        if status not in ("accepted", "rejected"):
            raise ValueError(f"Invalid status: {status!r}")

        confidence = payload.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise ValueError(f"Invalid confidence: {confidence!r}")
        confidence_val = float(confidence)

        if status == "rejected" or confidence_val < min_confidence:
            reason = payload.get("reason") or f"Confidence {confidence_val:.2f} below {min_confidence:.2f}."
            return TranslatedQuery(
                status="rejected",
                confidence=confidence_val,
                record_type=self.catalog["record_type"],
                scope_filter=self.catalog["scope_filter"],
                reason=reason,
            )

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
        order_by = self._validate_order_by(payload.get("order_by"), fields_by_name, allowed_directions)

        limit = payload.get("limit")
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
                raise ValueError(f"Invalid limit: {limit!r}")
            limit = min(limit, max_limit)

        return TranslatedQuery(
            status="accepted",
            confidence=confidence_val,
            record_type=self.catalog["record_type"],
            scope_filter=self.catalog["scope_filter"],
            query_type=query_type,
            filters=filters,
            order_by=order_by,
            limit=limit,
        )

    def translate(self, user_query: str, verbose: bool = False) -> TranslatedQuery:
        raw_response = self.fetch_llm_response(user_query=user_query, verbose=verbose)
        return self.parse_response(raw_response)