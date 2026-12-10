
import time
import logging
from typing import Any
from pathlib import Path
from softmaxx.config import (
    AppConfig, 
    get_logger_config, 
    get_database_config, 
    DatabaseConfig
)
from scripts.plant.log.query.translator import (
    QueryTranslator,
    CatalogTranslator,
    TranslatedQuery,
    PlantLogQueryTranslator
)

from scripts.plant.log.query.planner import (
    PlantLogQueryPlanner,
    QueryPlanner,
    QueryPlan
)

from scripts.plant.log.query.compiler import (
    SQLCompiler,
    CompiledSQL,
)

from scripts.plant.log.query.executor import (
   ExecutionResult,
   SQLExecutor
)

from scripts.plant.log.query.formatter import (
   ResultFormatter,
   PlantLogFormatter
)


from softmaxx.boxgpt.client.llm import DigitalOceanClient


logger = logging.getLogger("main." + __name__)

queries_01 = [
    "Show stoppages on VRM with remarks mentioning vibration after May 1, 2024",
    "How many stoppages happened in PROD on U2RAML1 in February 2026?",
    "Total downtime hours and average duration by reason on CM and VRM in 2024",
    "show vertical roller mill stoppages between 9pm and 10 pm on mondays",
    "total stoppage hours and average duration by department on CM in 2024",
    "how many stoppages happened on CM or VRM with remarks containing kiln",
    "what is the average salary of operators in the cement mill"

]


queries_02 = [
    "show VRM stoppages on 2023-11-22 with stoppage hours >= 1",
    "cement mill logs from yesterday",
    "stoppages longer than 45 mins",
    "stoppages over 2 hours",
    "chute jaamed in remarks",
    "mill tripped at 10:20",
    "count the number of incidents where stoppage hours is more than half hours",
    "show me stoppage due to parrots in coal mines"
]

queries_03 = [
    "count the number of incidents where stoppage hours is 0.5",
    "show VRM stoppages on 2023-11-22 with stoppage hours >= 1",
    "show me stoppage due to parrots in coal mines",
]

queries_04 = [
    "show cement mill stoppages longer than 45 mins",
    "find logs where remarks say chute jammed",
    "show raw mill incidents that stopped after 10:20",
]

queries_05 = [
    "total stoppage hours and average duration by department on CM in 2024",
    "how many stoppages happened on CM or VRM with remarks containing kiln",
    "show vertical roller mill stoppages between 9pm and 10 pm on mondays"
]
queries = [
    "find vertical roller mill stopagges between 9pm and 10 pm on all days"
]

def test_llm_response(
    config: dict[str, Any], 
    query: str, 
    verbose: bool = False
) -> str:
    translator: QueryTranslator = CatalogTranslator(
        model=DigitalOceanClient.SONNET_55_MODEL,
        prompt_path=config["sys_prompt_path"],
        catalog_path=config["catalog_path"],
        constraints_path=config["constraints_path"],
    )
    response = translator.fetch_llm_response(user_query=query, verbose=verbose) 
    logger.info("query=%s, \n response=%s", query, response)
    time.sleep(1)


def test_translation(
    config: dict[str, Any], 
    query: str, 
    verbose: bool = False
) -> TranslatedQuery:
    
    translator: QueryTranslator = PlantLogQueryTranslator (
        model=DigitalOceanClient.SONNET_55_MODEL,
        prompt_path=config["sys_prompt_path"],
        catalog_path=config["catalog_path"],
        constraints_path=config["constraints_path"],
    )

    response = translator.translate(user_query=query, verbose=verbose)
    logger.info("query=%s, \n Translation=%s", query, response.to_json())
    time.sleep(1)
    return response


def test_plan_compiler(
    config, query: str, 
    verbose: bool = False
) -> Any:
    translated_query: TranslatedQuery = test_translation(config, query, verbose=verbose)
    if translated_query.status != "accepted":
        logger.error(
            "Query rejected (confidence=%.2f): %s",
            translated_query.confidence,
            translated_query.reason,
        )
        return None

    query_planner: QueryPlanner = PlantLogQueryPlanner(
        catalog_path=config["catalog_path"],
        table="plant_log",
    )

    query_plan: QueryPlan = query_planner.build(translated_query)
    # print(query_plan.to_json())
    sql_compiler = SQLCompiler()
    compiled_sql: CompiledSQL = sql_compiler.compile(query_plan)
    logger.info("query=[ %s ], \n SQL=%s", query, compiled_sql.to_executable_sql())
    return compiled_sql

def test_kv_result(
    db_uri, config, 
    query: str, 
    verbose: bool = False
):
    compiled_sql: CompiledSQL = test_plan_compiler(config=config, query=query, verbose=verbose)
    if not compiled_sql:
        logger.error("Unable to translate the query...")
        return 

    executor = SQLExecutor(db_uri=db_uri)
    result: ExecutionResult = executor.execute(
        sql=compiled_sql.sql,
        params=compiled_sql.params,
        query_type=compiled_sql.query_type,
    )

    formatter: ResultFormatter = PlantLogFormatter()
    for row in result.rows:
        formatted_row = formatter.format(row)
        logger.info("record: %s \n", formatted_row)


def main():

    code_dir = Path("~/code/github/boxgpt/scripts/plant/log/query").expanduser()
    sys_prompt_path = code_dir / "sys_prompt.txt"
    catalog_path = code_dir / "catalog.json"
    constraints_path = code_dir / "constraints.json"
    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_uri = db_config.get_uri()

    config = {
        "code_dir": code_dir,
        "sys_prompt_path": sys_prompt_path,
        "catalog_path": catalog_path,
        "constraints_path": constraints_path
    }
    
    for query in queries:
        test_kv_result(
            db_uri=db_uri, 
            config=config, 
            query=query, 
            verbose=True
        )

if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
