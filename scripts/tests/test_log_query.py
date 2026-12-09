
import time
import logging
from softmaxx.config import AppConfig, get_logger_config
from scripts.excel.query.log.translator import call_llm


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

def main():
    
    for query in queries:
        response = call_llm(
            db_query=query,
            verbose=True
        ) 
        logger.info("query=%s, \n response=%s", query, response)
        time.sleep(1)
        

if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
