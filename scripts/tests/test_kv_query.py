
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
from scripts.excel.query.log.translator import (
    QueryTranslator,
    CatalogTranslator,
    TranslatedQuery,
  
)
from scripts.excel.query.log.compiler import (
    KeyValueCompiler, 
    SqlCompiler, 
    BuiltSqlQuery
)

from softmaxx.boxgpt.client.llm import DigitalOceanClient
from scripts.excel.query.log.plan import build_query_plan
from scripts.excel.query.log.executor import execute_sql, ExecutionResult
from scripts.excel.query.log.formatter import ResultFormatter, KeyValueFormatter


logger = logging.getLogger("main." + __name__)


queries_01 = [
    "show VRM stoppages on 2023-11-22 with stoppage hours >= 1",
    "cement mill logs from yesterday",
    "stoppages longer than 45 mins",
    "stoppages over 2 hours",
    "chute jaamed in remarks",
    "mill tripped at 10:20",
    "count the number of incidents where stoppage hours is more than half hours",
    "show me stoppage due to parrots in coal mines"
]

queries_02 = [
    "count the number of incidents where stoppage hours is 0.5",
    "show VRM stoppages on 2023-11-22 with stoppage hours >= 1",
    "show me stoppage due to parrots in coal mines",
]

queries_03 = [
    "show cement mill stoppages longer than 45 mins",
    "find logs where remarks say chute jammed",
    "show raw mill incidents that stopped after 10:20",
]

queries = [
    "find vertical roller mill stopagges between 9pm and 10 pm"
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
    
    translator: QueryTranslator = CatalogTranslator(
        model=DigitalOceanClient.SONNET_55_MODEL,
        prompt_path=config["sys_prompt_path"],
        catalog_path=config["catalog_path"],
        constraints_path=config["constraints_path"],
    )

    response = translator.translate(user_query=query, verbose=verbose)
    logger.info("query=%s, \n Translation=%s", query, response.to_json())
    time.sleep(1)
    return response


def test_kv_plan_compiler(
    config, query: str, 
    verbose: bool = False
) -> BuiltSqlQuery:
    translated_query: TranslatedQuery = test_translation(config, query, verbose=verbose)
    if translated_query.status != "accepted":
        logger.error(
            "Query rejected (confidence=%.2f): %s",
            translated_query.confidence,
            translated_query.reason,
        )
        return None

    query_plan = build_query_plan(translated_query)
    sql_compiler: SqlCompiler = KeyValueCompiler(table_name="excel_clean_kv")
    sql_query: BuiltSqlQuery = sql_compiler.compile(query_plan)
    logger.info("query=[ %s ], \n SQL=%s", query, sql_query.to_executable_sql())
    return sql_query

def test_kv_result(
    db_uri, config, 
    query: str, 
    verbose: bool = False
):
    sql_query: BuiltSqlQuery = test_kv_plan_compiler(config=config, query=query, verbose=verbose)
    if not sql_query:
        logger.error("Unable to translate the query...")
        return 
    
    result: ExecutionResult = execute_sql(
        sql=sql_query.sql, 
        params=sql_query.params,
        db_uri=db_uri
    )

    formatter: ResultFormatter = KeyValueFormatter(catalog_path=config["catalog_path"])
    formatted_rows = formatter.format(result.rows)
    for formatted_row in formatted_rows:
        logger.info("record: %s \n", formatted_row)



def main():

    code_dir = Path("~/code/github/boxgpt/scripts/excel/query/log").expanduser()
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
    
    for query in queries_01:
        test_kv_result(db_uri, config, query)

if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
