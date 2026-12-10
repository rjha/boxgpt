from __future__ import annotations
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from softmaxx.boxgpt.client.llm import DigitalOceanClient
from plugin.excel.log.query.compiler import SQLCompiler
from plugin.excel.log.query.executor import SQLExecutor
from plugin.excel.log.query.formatter import PlantLogFormatter, ResultFormatter
from plugin.excel.log.query.planner import PlantLogQueryPlanner, QueryPlanner
from plugin.excel.log.query.translator import PlantLogQueryTranslator, QueryTranslator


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
        self.log_stage("User Query", user_query, verbose=verbose)
        translated = self._translator.translate(user_query=user_query, verbose=verbose)
        self.log_stage("Translation", translated, verbose=verbose)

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
            ).to_dict()

        try:
            plan = self._planner.build(translated)
            self.log_stage("Query Plan", plan, verbose=verbose)

            compiled = self._compiler.compile(plan)
            self.log_stage(
                "Compiled SQL",
                f"sql: {compiled.sql}\n"
                f"params: {compiled.params}\n"
                f"executable_sql:\n{compiled.to_executable_sql()}",
                verbose=verbose,
            )

            exec_result = self._executor.execute(
                sql=compiled.sql,
                params=compiled.params,
                query_type=compiled.query_type,
            )
            self.log_stage(
                "Execution Result",
                {
                    "query_type": exec_result.query_type,
                    "row_count": exec_result.row_count,
                },
                verbose=verbose,
            )

            formatted_rows = [
                self._formatter.format(row, include_nulls=self.include_nulls)
                for row in exec_result.rows
            ]
            self.log_stage(
                "Formatted Output",
                {
                    "row_count": len(formatted_rows),
                    "sample": formatted_rows[:5],
                },
                verbose=verbose,
            )

            return PipelineOutput(
                status="ok",
                query=user_query,
                query_type=compiled.query_type,
                row_count=len(formatted_rows),
                data=formatted_rows,
            ).to_dict()

        except Exception as exc:
            logger.exception("Pipeline failed for query=%r", user_query)
            return PipelineOutput(
                status="error",
                query=user_query,
                query_type=translated.query_type,
                row_count=0,
                data=[],
                reason=str(exc),
            ).to_dict()

    def run_json(self, user_query: str, verbose: bool = False, indent: int = 2) -> str:
        output = self.run(user_query=user_query, verbose=verbose)
        return json.dumps(output, indent=indent, ensure_ascii=False, default=str)

    def log_stage(self, title: str, content: Any, verbose: bool = False) -> None:
        logger = logging.getLogger("main." + __name__)
        if not verbose:
            return
        logger.info(
            "\n---- %s ----\n%s\n----------------------------",
            title,
            content,
        )