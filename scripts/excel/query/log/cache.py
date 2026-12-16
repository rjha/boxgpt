import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CACHE_PATH = Path(__file__).with_name("llm_response_cache.json")


def _build_cache_key(
    user_query: str,
    model: str,
    prompt_path: Path,
    catalog_path: Path,
) -> str:
    """Build a deterministic SHA-256 cache key for query + model + prompt/catalog."""
    normalized_query = " ".join(user_query.strip().lower().split())
    prompt_digest = hashlib.sha256(prompt_path.read_bytes()).hexdigest()[:12]
    catalog_digest = hashlib.sha256(catalog_path.read_bytes()).hexdigest()[:12]
    payload = f"{model}|{prompt_digest}|{catalog_digest}|{normalized_query}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache(cache_path: Path) -> dict[str, Any]:
    """Load existing JSON cache from disk, or return an empty structure."""
    if not cache_path.exists():
        return {"entries": {}}
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        return {"entries": {}}
    return data


def get_cached_llm_response(
    user_query: str,
    model: str,
    prompt_path: Path,
    catalog_path: Path,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> str | None:
    """Return cached raw LLM response if present, else None."""
    key = _build_cache_key(user_query, model, prompt_path, catalog_path)
    cache_data = _load_cache(cache_path)
    entry = cache_data["entries"].get(key)
    if isinstance(entry, dict) and isinstance(entry.get("response"), str):
        return entry["response"]
    return None


def save_llm_response_to_cache(
    user_query: str,
    raw_response: str,
    model: str,
    prompt_path: Path,
    catalog_path: Path,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> str:
    """Save LLM response under its query hash and return the cache key."""
    key = _build_cache_key(user_query, model, prompt_path, catalog_path)
    cache_data = _load_cache(cache_path)
    cache_data["entries"][key] = {
        "user_query": user_query,
        "model": model,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "response": raw_response,
    }
    cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return key

"""
cached = get_cached_llm_response(user_query, model, prompt_path, catalog_path, cache_path)
if cached is not None:
    raw_response = cached
else:
    raw_response = fetch_llm_response(
        user_query=user_query,
        model=model,
        prompt_path=prompt_path,
        verbose=verbose,
    )
    save_llm_response_to_cache(
        user_query=user_query,
        raw_response=raw_response,
        model=model,
        prompt_path=prompt_path,
        catalog_path=catalog_path,
        cache_path=cache_path,
    )


"""