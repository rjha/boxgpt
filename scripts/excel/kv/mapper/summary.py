from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from scripts.constants import XOUT_DIR
from softmaxx.config import (
    AppConfig,
    get_logger_config,
)


logger = logging.getLogger(__name__)


def compress_unmapped_folder(
    source_dir: Path,
    output_path: Path,
    pattern: str = "*.kv.unmapped.json",
) -> List[Dict[str, Any]]:
    """Read all .kv.unmapped.json files in source_dir and write deduplicated raw_key + location info."""
    folder = Path(source_dir)
    unmapped_files = sorted(
        p for p in folder.glob(pattern)
        if p.is_file() and not p.name.startswith("_")
    )

    # raw_key -> (wb, sheet) -> set of coords
    grouped: Dict[str, Dict[Tuple[Any, Any], Set[Any]]] = {}

    for u_file in unmapped_files:
        with open(u_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        records = payload.get("unmapped_records", []) if isinstance(payload, dict) else payload
        logger.info("reading %s (records=%d)", u_file.name, len(records))

        for entry in records:
            if not isinstance(entry, dict):
                continue
            raw_key = entry.get("raw_key")
            if not raw_key:
                continue

            wb = entry.get("workbook")
            sheet = entry.get("sheet_name")
            coord = entry.get("coord")

            by_sheet = grouped.setdefault(raw_key, {})
            coords_set = by_sheet.setdefault((wb, sheet), set())
            if coord is not None:
                coords_set.add(coord)

    compressed: List[Dict[str, Any]] = []
    for raw_key in sorted(grouped.keys()):
        info_list: List[Dict[str, Any]] = []
        for (wb, sheet), coords_set in sorted(
            grouped[raw_key].items(),
            key=lambda item: (str(item[0][0] or ""), str(item[0][1] or "")),
        ):
            info_list.append({
                "wb": wb,
                "sheet": sheet,
                "coords": sorted(coords_set),
            })

        compressed.append({
            "raw_key": raw_key,
            "info": info_list,
        })

    out_file = Path(output_path)
    out_file.write_text(json.dumps(compressed, indent=2), encoding="utf-8")
    logger.info("wrote %d unique unmapped keys to %s", len(compressed), out_file)

    return compressed


def main() -> None:
  
    source_dir = (
        Path(XOUT_DIR)
        .expanduser()
        .resolve()
        .joinpath("excel", "kv", "grid02")
    )

    output_dir= (
        Path(XOUT_DIR)
        .expanduser()
        .resolve()
        .joinpath("excel", "kv", "grid02")
    )

    output_path = output_dir / "unmapped_keys_summary.json"
    compressed = compress_unmapped_folder(
        source_dir=source_dir,
        output_path=output_path,
    )
    print(f"Unique unmapped keys: {len(compressed)} -> {output_path}")


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()
