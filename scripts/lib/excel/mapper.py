from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from scripts.lib.excel.column import DateTimeColumn


class PerformanceKeyMapper:
    """Deterministic key mapper for performance_grid KV records using catalog.json."""

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip()).upper()

    @staticmethod
    def _infer_data_type(value: Any) -> str:
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        if isinstance(value, float):
            return "float"
        if value is None:
            return "null"
        return "str"

    @staticmethod
    def _compile_serial_pattern(pattern: str) -> Optional[re.Pattern[str]]:
        try:
            return re.compile(pattern, re.IGNORECASE)
        except re.error:
            unescaped = pattern.replace("\x08", r"\b")
            try:
                return re.compile(unescaped, re.IGNORECASE)
            except re.error:
                return None

    @staticmethod
    def infer_key_type(key: str, catalog: Dict[str, Any]) -> str:
        if not isinstance(key, str) or not key.strip():
            return "unknown"

        if DateTimeColumn.extract_period_info(key) is not None:
            return "period_key"

        norm_key = PerformanceKeyMapper._norm(key)
        assets = catalog.get("assets", {})
        metrics = catalog.get("metrics", {})
        sec_metrics = catalog.get("section_metrics", {})

        for alias in assets:
            if PerformanceKeyMapper._norm(alias) in norm_key:
                return "performance_row_key"

        for m_key in metrics:
            if PerformanceKeyMapper._norm(m_key) in norm_key:
                return "performance_row_key"

        for s_key in sec_metrics:
            if PerformanceKeyMapper._norm(s_key) in norm_key:
                return "performance_row_key"

        return "unclassified"

    @staticmethod
    def map_row_key(
        row_key: str,
        catalog: Dict[str, Any],
        llm_classifier: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        parts = [
            p.strip()
            for p in row_key.split(":")
            if p.strip() and p.strip() != "/"
        ]
        norm_parts = [PerformanceKeyMapper._norm(p) for p in parts]
        full_norm = " ".join(norm_parts)

        assets = catalog.get("assets", {})
        metrics = catalog.get("metrics", {})
        section_metrics = catalog.get("section_metrics", {})

        compiled_serials: List[re.Pattern[str]] = []
        for raw_pat in catalog.get("serial_patterns", []):
            compiled = PerformanceKeyMapper._compile_serial_pattern(raw_pat)
            if compiled is not None:
                compiled_serials.append(compiled)

        matched_asset: Optional[str] = None
        matched_serial: Optional[str] = None
        best_asset_len = -1

        for raw_alias, asset_cfg in assets.items():
            norm_alias = PerformanceKeyMapper._norm(raw_alias)
            boundary_pat = rf"(?<![A-Z0-9]){re.escape(norm_alias)}(?![A-Z0-9])"
            if re.search(boundary_pat, full_norm):
                if len(norm_alias) > best_asset_len:
                    best_asset_len = len(norm_alias)
                    matched_asset = asset_cfg.get("asset")
                    matched_serial = asset_cfg.get("default_serial")

        if matched_serial is None:
            for pat in compiled_serials:
                match = pat.search(row_key)
                if match:
                    if match.lastindex:
                        matched_serial = match.group(1).upper()
                    else:
                        matched_serial = match.group(0).upper()
                    break

        matched_metric: Optional[str] = None
        best_metric_len = -1

        all_metrics = {**metrics, **section_metrics}
        for raw_metric, canonical_metric in all_metrics.items():
            norm_metric = PerformanceKeyMapper._norm(raw_metric)
            if norm_metric in full_norm:
                if len(norm_metric) > best_metric_len:
                    best_metric_len = len(norm_metric)
                    matched_metric = canonical_metric

        llm_used = False
        if (matched_asset is None or matched_metric is None) and llm_classifier is not None:
            suggestion = llm_classifier(row_key, catalog) or {}
            llm_used = True
            if matched_asset is None and suggestion.get("asset"):
                matched_asset = suggestion["asset"]
            if matched_serial is None and suggestion.get("asset_serial_no"):
                matched_serial = suggestion["asset_serial_no"]
            if matched_metric is None and suggestion.get("metric"):
                matched_metric = suggestion["metric"]

        missing_fields: List[str] = []
        if matched_asset is None:
            missing_fields.append("asset")
        if matched_metric is None:
            missing_fields.append("metric")

        return {
            "asset": matched_asset,
            "asset_serial_no": matched_serial,
            "metric": matched_metric,
            "segments": parts,
            "llm_classified": llm_used,
            "is_clean": len(missing_fields) == 0,
            "missing_fields": missing_fields,
        }

    @staticmethod
    def map_period_key(
        col_key: str,
        catalog: Optional[Dict[str, Any]] = None,
        llm_classifier: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        period_info = DateTimeColumn.extract_period_info(col_key)
        if period_info is not None:
            return period_info

        if llm_classifier is not None:
            return llm_classifier(col_key, catalog or {})

        return None

    @staticmethod
    def map_kv_record(
        record: Dict[str, Any],
        catalog: Dict[str, Any],
        workbook: Optional[str] = None,
        sheet_name: Optional[str] = None,
        llm_row_classifier: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        llm_period_classifier: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        raw_row_key = record.get("row_key", "")
        raw_col_key = record.get("col_key", "")
        value = record.get("value")
        wb = workbook or record.get("workbook")
        sh = sheet_name or record.get("sheet_name")
        coord = record.get("coord")
        row_idx = record.get("row_idx")

        row_mapped = PerformanceKeyMapper.map_row_key(
            raw_row_key,
            catalog,
            llm_classifier=llm_row_classifier,
        )
        period_info = PerformanceKeyMapper.map_period_key(
            raw_col_key,
            catalog,
            llm_classifier=llm_period_classifier,
        )

        row_key_type = PerformanceKeyMapper.infer_key_type(raw_row_key, catalog)
        col_key_type = PerformanceKeyMapper.infer_key_type(raw_col_key, catalog)

        unmapped_entries: List[Dict[str, Any]] = []
        if not row_mapped["is_clean"]:
            unmapped_entries.append({
                "key_role": "row_key",
                "key_type": row_key_type,
                "raw_key": raw_row_key,
                "missing_fields": row_mapped["missing_fields"],
                "partial_match": {
                    "asset": row_mapped["asset"],
                    "asset_serial_no": row_mapped["asset_serial_no"],
                    "metric": row_mapped["metric"],
                },
                "workbook": wb,
                "sheet_name": sh,
                "coord": coord,
                "row_idx": row_idx,
            })

        if period_info is None:
            unmapped_entries.append({
                "key_role": "col_key",
                "key_type": col_key_type,
                "raw_key": raw_col_key,
                "missing_fields": ["period_info"],
                "partial_match": None,
                "workbook": wb,
                "sheet_name": sh,
                "coord": coord,
                "row_idx": row_idx,
            })

        mapped_record = {
            "metadata": {
                "workbook": wb,
                "sheet_name": sh,
                "coord": coord,
                "row_idx": row_idx,
                "raw_row_key": raw_row_key,
                "raw_col_key": raw_col_key,
                "row_key_type": row_key_type,
                "col_key_type": col_key_type,
                "llm_classified": row_mapped["llm_classified"],
                "is_clean": len(unmapped_entries) == 0,
            },
            "asset": row_mapped["asset"],
            "asset_serial_no": row_mapped["asset_serial_no"],
            "metric": row_mapped["metric"],
            "period_info": period_info,
            "value": value,
            "data_type": PerformanceKeyMapper._infer_data_type(value),
        }

        return mapped_record, unmapped_entries


def process_kv_with_catalog(
    kv_json_path: str | Path,
    catalog_json_path: str | Path,
    mapped_output_path: str | Path,
    unmapped_output_path: str | Path = "unmapped_keys.json",
    workbook: Optional[str] = None,
    sheet_name: Optional[str] = None,
) -> Dict[str, Any]:
    with open(kv_json_path, "r", encoding="utf-8") as f:
        kv_data = json.load(f)
    with open(catalog_json_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if isinstance(kv_data, list):
        records = kv_data
        wb_name = workbook
        sh_name = sheet_name
    else:
        records = kv_data.get("records", [])
        wb_name = workbook or kv_data.get("workbook")
        sh_name = sheet_name or kv_data.get("sheet_name")

    mapped_records: List[Dict[str, Any]] = []
    unmapped_index: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for rec in records:
        mapped_rec, unmapped_list = PerformanceKeyMapper.map_kv_record(
            rec,
            catalog,
            workbook=wb_name,
            sheet_name=sh_name,
        )
        mapped_records.append(mapped_rec)

        for entry in unmapped_list:
            dedup_key = (entry["key_role"], entry["raw_key"])
            location = {
                "workbook": entry["workbook"],
                "sheet_name": entry["sheet_name"],
                "coord": entry["coord"],
                "row_idx": entry["row_idx"],
            }
            if dedup_key not in unmapped_index:
                unmapped_index[dedup_key] = {
                    "key_role": entry["key_role"],
                    "key_type": entry["key_type"],
                    "raw_key": entry["raw_key"],
                    "missing_fields": entry["missing_fields"],
                    "partial_match": entry["partial_match"],
                    "occurrence_count": 1,
                    "sample_locations": [location],
                }
            else:
                existing = unmapped_index[dedup_key]
                existing["occurrence_count"] += 1
                if len(existing["sample_locations"]) < 5:
                    existing["sample_locations"].append(location)

    unmapped_keys = list(unmapped_index.values())

    mapped_payload = {
        "catalog_version": catalog.get("version"),
        "sheet_shape": catalog.get("sheet_shape"),
        "workbook": wb_name,
        "sheet_name": sh_name,
        "total_records": len(mapped_records),
        "clean_records": sum(1 for r in mapped_records if r["metadata"]["is_clean"]),
        "records": mapped_records,
    }

    unmapped_payload = {
        "catalog_version": catalog.get("version"),
        "sheet_shape": catalog.get("sheet_shape"),
        "workbook": wb_name,
        "sheet_name": sh_name,
        "unmapped_key_count": len(unmapped_keys),
        "unmapped_keys": unmapped_keys,
    }

    with open(mapped_output_path, "w", encoding="utf-8") as f:
        json.dump(mapped_payload, f, indent=2)

    with open(unmapped_output_path, "w", encoding="utf-8") as f:
        json.dump(unmapped_payload, f, indent=2)

    return {
        "mapped_payload": mapped_payload,
        "unmapped_payload": unmapped_payload,
    }