from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from scripts.lib.excel.mapper import PerformanceKeyMapper
from scripts.lib.excel.keys import resolve_kv_file_name
from scripts.constants import XOUT_DIR
from softmaxx.config import (
    AppConfig,
    get_logger_config,
)


logger = logging.getLogger(__name__)


def _derive_workbook_and_sheet(
    kv_path: Path,
    kv_data: Any,
    workbook_name: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    kv_file_name = resolve_kv_file_name(kv_path)
    wb = workbook_name or kv_file_name

    sh: Optional[str] = None
    if isinstance(kv_data, dict):
        sh = kv_data.get("sheet_name")
        if not sh and isinstance(kv_data.get("metadata"), dict):
            sh = kv_data["metadata"].get("sheet_name")

    return wb, sh


def process_kv_file(
    kv_file: Path,
    catalog: Dict[str, Any],
    target_dir: Path,
    workbook_name: Optional[str] = None,
) -> None:
    with open(kv_file, "r", encoding="utf-8") as f:
        kv_data = json.load(f)

    records = kv_data.get("kv_records", []) if isinstance(kv_data, dict) else kv_data
    wb_name, sh_name = _derive_workbook_and_sheet(kv_file, kv_data, workbook_name)
    logger.info("processing kv_file=%s, records=%d", kv_file, len(records))
    logger.info("workbook name=%s, sheet name=%s", wb_name, sh_name)

    mapped_records: List[Dict[str, Any]] = []
    unmapped_records: List[Dict[str, Any]] = []

    for rec in records:
        mapped_rec, unmapped_list = PerformanceKeyMapper.map_kv_record(
            rec,
            catalog,
            workbook=wb_name,
            sheet_name=sh_name,
        )
        mapped_records.append(mapped_rec)
        for entry in unmapped_list:
            unmapped_records.append({
                "source_file": kv_file.name,
                **entry,
            })

    prefix = resolve_kv_file_name(kv_file)

    mapped_payload = {
        "catalog_version": catalog.get("version"),
        "sheet_shape": catalog.get("sheet_shape"),
        "source_file": kv_file.name,
        "workbook": wb_name,
        "sheet_name": sh_name,
        "total_records": len(mapped_records),
        "clean_records": sum(1 for r in mapped_records if r["metadata"]["is_clean"]),
        "records": mapped_records,
    }

    unmapped_payload = {
        "catalog_version": catalog.get("version"),
        "sheet_shape": catalog.get("sheet_shape"),
        "source_file": kv_file.name,
        "workbook": wb_name,
        "sheet_name": sh_name,
        "unmapped_count": len(unmapped_records),
        "unmapped_records": unmapped_records,
    }

    out_mapped_path = target_dir / f"{prefix}.kv.out.json"
    out_unmapped_path = target_dir / f"{prefix}.kv.unmapped.json"

    out_mapped_path.write_text(json.dumps(mapped_payload, indent=2), encoding="utf-8")
    out_unmapped_path.write_text(json.dumps(unmapped_payload, indent=2), encoding="utf-8")


def run_folder_catalog_mapper(
    source_dir: Path,
    catalog_json_path: Path,
    target_dir: Path,
    pattern: str = "*.kv.json",
    workbook_name: Optional[str] = None,
) -> None:
    kv_folder = Path(source_dir)
    out_folder = Path(target_dir)

    with open(catalog_json_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    kv_files = sorted(
        p for p in kv_folder.glob(pattern)
        if p.is_file() and not p.name.startswith("_")
    )

    for kv_file in kv_files:
        process_kv_file(
            kv_file=kv_file,
            catalog=catalog,
            target_dir=out_folder,
            workbook_name=workbook_name,
        )


def main() -> None:
    source_dir = XOUT_DIR / "excel" / "kv" / "grid02"
    target_dir = XOUT_DIR / "excel" / "kv" / "grid02"
    run_folder_catalog_mapper(
        source_dir=source_dir,
        catalog_json_path=Path(__file__).with_name("catalog.json"),
        target_dir=target_dir,
    )


if __name__ == "__main__":
    AppConfig.load()
    local_log_config = get_logger_config("local")
    AppConfig.init_logging(log_file=local_log_config.log_file)
    main()