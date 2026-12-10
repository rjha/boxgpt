
import logging
from pathlib import Path
from softmaxx.config import (
    AppConfig, 
    get_logger_config, 
    get_database_config, 
    DatabaseConfig,
)

from plugin.excel.log.query.pipe import PlantLogQueryPipeline
from softmaxx.boxgpt.client.llm import DigitalOceanClient

logger = logging.getLogger("main." + __name__)


queries = [
    "find vertical roller mill stopagges between 9pm and 10 pm on all days"
]


def main():

    query_resource_dir = (
        Path(AppConfig.get("resource_dir"))
        .expanduser()
        .resolve()
        .joinpath("plugin", "excel", "log", "query")
    )

    sys_prompt_path = query_resource_dir / "sys_prompt.txt"
    catalog_path = query_resource_dir / "catalog.json"
    constraints_path = query_resource_dir / "constraints.json"

    db_config: DatabaseConfig = get_database_config("linux_pc")
    db_uri = db_config.get_uri()

    pipe = PlantLogQueryPipeline(
        prompt_path=sys_prompt_path,
        catalog_path=catalog_path,
        constraints_path=constraints_path,
        db_uri=db_uri,
        model=DigitalOceanClient.SONNET_55_MODEL,
    )

    for query in queries:
       result = pipe.run_json(user_query=query, verbose=True)
       logger.info(result)


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
