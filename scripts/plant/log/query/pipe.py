from __future__ import annotations
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from softmaxx.boxgpt.client.llm import DigitalOceanClient
from scripts.plant.log.query.compiler import SQLCompiler
from scripts.plant.log.query.executor import SQLExecutor
from scripts.plant.log.query.formatter import PlantLogFormatter, ResultFormatter
from scripts.plant.log.query.planner import PlantLogQueryPlanner, QueryPlanner
from scripts.plant.log.query.translator import PlantLogQueryTranslator, QueryTranslator


@dataclass
class PipelineOutput:
    status: str  # "ok" | "rejected" | "error"
    query: str
    query_type: str | None = None
    row_count: int = 0
    data: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    debug: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.debug is None:
            payload.pop("debug", None)
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)


class PlantLogQueryPipeline:
    """Runs a natural language plant_log query through translation, planning, compilation, execution, and formatting."""

    def __init__(
        self,
        prompt_path: Path,
        catalog_path: Path,
        constraints_path: Path,
        db_uri: str,
        model: str = DigitalOceanClient.SONNET_55_MODEL,
        table: str = "plant_log",
        include_nulls: bool = False,
    ) -> None:
        self.prompt_path = prompt_path
        self.catalog_path = catalog_path
        self.constraints_path = constraints_path
        self.db_uri = db_uri
        self.include_nulls = include_nulls

        self._translator: QueryTranslator = PlantLogQueryTranslator(
            model=model,
            prompt_path=prompt_path,
            catalog_path=catalog_path,
            constraints_path=constraints_path,
        )
        self._planner: QueryPlanner = PlantLogQueryPlanner(
            catalog_path=catalog_path,
            table=table,
        )
        self._compiler: SQLCompiler = SQLCompiler()
        self._executor: SQLExecutor = SQLExecutor(db_uri=db_uri)
        self._formatter: ResultFormatter = PlantLogFormatter()

    def run(self, user_query: str, verbose: bool = False) -> dict[str, Any]:
        logger = logging.getLogger("main." + __name__)
        debug: dict[str, Any] | None = {} if verbose else None

        translated = self._translator.translate(user_query=user_query, verbose=verbose)
        if debug is not None:
            debug["translation"] = (
                translated.to_dict() if hasattr(translated, "to_dict") else asdict(translated)
            )
            logger.info("[VERBOSE] query=%s\nTranslation=%s", user_query, translated.to_json())

        if translated.status != "accepted":
            reason = translated.reason or f"Query rejected with status: {translated.status}"
            logger.error(
                "Query rejected (confidence=%.2f): %s",
                translated.confidence,
                reason,
            )
            return PipelineOutput(
                status="rejected",
                query=user_query,
                query_type=translated.query_type,
                row_count=0,
                data=[],
                reason=reason,
                debug=debug,
            ).to_dict()

        try:
            plan = self._planner.build(translated)
            if debug is not None:
                debug["query_plan"] = plan.to_dict() if hasattr(plan, "to_dict") else asdict(plan)
                logger.info("[VERBOSE] QueryPlan=%s", plan.to_json())

            compiled = self._compiler.compile(plan)
            if debug is not None:
                debug["compiled_sql"] = {
                    "sql": compiled.sql,
                    "params": compiled.params,
                    "executable_sql": compiled.to_executable_sql(),
                }
                logger.info("[VERBOSE] query=[ %s ]\nSQL=%s", user_query, compiled.to_executable_sql())

            exec_result = self._executor.execute(
                sql=compiled.sql,
                params=compiled.params,
                query_type=compiled.query_type,
            )
            if debug is not None:
                debug["raw_row_count"] = exec_result.row_count
                logger.info("[VERBOSE] raw_row_count=%d", exec_result.row_count)

            formatted_rows = [
                self._formatter.format(row, include_nulls=self.include_nulls)
                for row in exec_result.rows
            ]

            return PipelineOutput(
                status="ok",
                query=user_query,
                query_type=compiled.query_type,
                row_count=len(formatted_rows),
                data=formatted_rows,
                debug=debug,
            ).to_dict()

        except Exception as exc:
            logger.exception("Pipeline failed for query=%r", user_query)
            if debug is not None:
                debug["error_type"] = type(exc).__name__
            return PipelineOutput(
                status="error",
                query=user_query,
                query_type=translated.query_type,
                row_count=0,
                data=[],
                reason=str(exc),
                debug=debug,
            ).to_dict()

    def run_json(self, user_query: str, verbose: bool = False, indent: int = 2) -> str:
        output = self.run(user_query=user_query, verbose=verbose)
        return json.dumps(output, indent=indent, ensure_ascii=False, default=str)