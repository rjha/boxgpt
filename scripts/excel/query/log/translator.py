import logging
from pathlib import Path
from softmaxx.boxgpt.client.llm import DigitalOceanClient
from softmaxx.config import AppConfig


logger = logging.getLogger("main." + __name__)
SYS_PROMPT_PATH = Path(__file__).with_name("sys_prompt.txt")
# get a lazy instance 
_client: DigitalOceanClient | None = None


def _get_client() -> DigitalOceanClient:
    """Lazily create DigitalOceanClient once after AppConfig is initialized."""
    global _client
    if _client is None:
       api_keys = AppConfig.get("api_keys")
       _client = DigitalOceanClient(api_key=api_keys["DO_INFERENCE_KEY"])

    return _client


def call_llm(
    db_query: str, 
    model: str = DigitalOceanClient.SONNET_55_MODEL, 
    verbose: bool = False
) -> str:
    
    system_prompt = SYS_PROMPT_PATH.read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": db_query},
    ]

    response = _get_client().chat_stream(
        model=model,
        llm_messages=messages,
        temperature=0,
        verbose=verbose,
    )

    return response

