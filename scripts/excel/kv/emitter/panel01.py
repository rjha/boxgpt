from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from scripts.constants import XOUT_DIR


class PanelSpec(BaseModel):
    panel_id: str
    col_start: str
    col_end: str
    label_col: str
    unit_col: Optional[str] = None
    value_cols: List[str]
    first_header_row: int = 2
    header_row_mode: str = "fixed"  # "fixed" | "reheader_on_repeat"
    section_rows_enabled: bool = True
    parent_rows_enabled: bool = True
    child_label_prefixes: List[str] = Field(default_factory=lambda: ["UNIT-", "UNIT "])
    no_data_tokens: List[str] = Field(default_factory=lambda: ["*"])
    error_prefixes: List[str] = Field(default_factory=lambda: ["#"])


class MultiPanelPolicy(BaseModel):
    policy_version: str = "1.0"
    sheet_shape: str = "multi_panel_grid"
    banner_rows: List[int] = Field(default_factory=lambda: [1])
    skip_hidden_rows: bool = True
    skip_hidden_cells: bool = True
    panels: List[PanelSpec]


class PanelKVItem(BaseModel):
    panel_id: str
    row_idx: int
    row_key: str
    col_key: str
    unit: Optional[str] = None
    value: Any
    report_timestamp: Optional[str] = None


class MultiPanelOutput(BaseModel):
    sheet_name: Optional[str] = None
    report_timestamp: Optional[str] = None
    items: List[PanelKVItem] = Field(default_factory=list)
    no_data_items: List[Dict[str, Any]] = Field(default_factory=list)
    cell_errors: List[Dict[str, Any]] = Field(default_factory=list)


def is_non_empty(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str) and val.strip() == "":
        return False
    return True


def clean_str(val: Any) -> str:
    return " ".join(str(val).strip().split())


def emit_multi_panel_kv(
    raw_dump: Dict[str, Any],
    policy: MultiPanelPolicy,
) -> MultiPanelOutput:
    rows = sorted(raw_dump.get("rows", []), key=lambda r: r["row_idx"])
    row_map: Dict[int, Dict[str, Dict[str, Any]]] = {
        r["row_idx"]: {c["col_letter"]: c for c in r.get("cells", [])}
        for r in rows
    }

    report_ts: Optional[str] = None
    for b_row in policy.banner_rows:
        for cell in row_map.get(b_row, {}).values():
            if is_non_empty(cell.get("value")):
                report_ts = str(cell["value"]).strip()
                break
        if report_ts:
            break

    output = MultiPanelOutput(
        sheet_name=raw_dump.get("sheet_name"),
        report_timestamp=report_ts,
    )

    for panel in policy.panels:
        hdr_row = row_map.get(panel.first_header_row, {})
        label_hdr = clean_str(hdr_row.get(panel.label_col, {}).get("value", ""))

        col_headers: Dict[str, str] = {}
        for vc in panel.value_cols:
            hv = hdr_row.get(vc, {}).get("value")
            if is_non_empty(hv):
                col_headers[vc] = clean_str(hv)

        section_key: Optional[str] = None
        parent_key: Optional[str] = None

        for r in rows:
            r_idx = r["row_idx"]
            if r_idx in policy.banner_rows or r_idx <= panel.first_header_row:
                continue
            if policy.skip_hidden_rows and r.get("hidden_row", False):
                continue

            cells = row_map[r_idx]

            def cell_val(col_l: Optional[str]) -> Any:
                if not col_l:
                    return None
                c = cells.get(col_l, {})
                if policy.skip_hidden_cells and c.get("hidden_cell", False):
                    return None
                return c.get("value")

            lbl_val = cell_val(panel.label_col)
            unit_val = cell_val(panel.unit_col)
            val_map = {vc: cell_val(vc) for vc in panel.value_cols}

            # Blank row in this panel resets active parent_key
            if (
                not is_non_empty(lbl_val)
                and not is_non_empty(unit_val)
                and not any(is_non_empty(v) for v in val_map.values())
            ):
                parent_key = None
                continue

            # Repeated header row inside a panel (e.g., Row 18: Sample | AVG %)
            if (
                panel.header_row_mode == "reheader_on_repeat"
                and is_non_empty(lbl_val)
                and clean_str(lbl_val).lower() == label_hdr.lower()
            ):
                parent_key = None
                col_headers = {}
                for vc in panel.value_cols:
                    hv = val_map.get(vc)
                    if is_non_empty(hv):
                        col_headers[vc] = clean_str(hv)
                continue

            has_any_val = any(is_non_empty(v) for v in val_map.values())

            # Label-only row with no values opens a section or a parent group key
            if is_non_empty(lbl_val) and not has_any_val:
                label_clean = clean_str(lbl_val)
                parent_key = None
                if panel.section_rows_enabled and section_key is None:
                    section_key = label_clean
                elif panel.parent_rows_enabled:
                    parent_key = label_clean
                else:
                    section_key = label_clean
                continue

            if not is_non_empty(lbl_val):
                continue

            row_label = clean_str(lbl_val)
            unit_str = clean_str(unit_val) if is_non_empty(unit_val) else None

            # Pop parent_key if the current row is not a child of that parent
            if parent_key is not None and panel.child_label_prefixes:
                upper_lbl = row_label.upper()
                if not any(
                    upper_lbl.startswith(p.upper()) for p in panel.child_label_prefixes
                ):
                    parent_key = None

            parts = [p for p in [section_key, parent_key, row_label] if p]
            row_key = " : ".join(parts)

            for vc, col_hdr in col_headers.items():
                raw_v = val_map.get(vc)
                if not is_non_empty(raw_v):
                    continue

                if isinstance(raw_v, str):
                    sval = raw_v.strip()
                    if sval in panel.no_data_tokens:
                        output.no_data_items.append({
                            "panel_id": panel.panel_id,
                            "row_idx": r_idx,
                            "row_key": row_key,
                            "col_key": col_hdr,
                            "token": sval,
                        })
                        continue
                    if any(sval.startswith(p) for p in panel.error_prefixes):
                        output.cell_errors.append({
                            "panel_id": panel.panel_id,
                            "row_idx": r_idx,
                            "row_key": row_key,
                            "col_key": col_hdr,
                            "error": sval,
                        })
                        continue

                output.items.append(
                    PanelKVItem(
                        panel_id=panel.panel_id,
                        row_idx=r_idx,
                        row_key=row_key,
                        col_key=col_hdr,
                        unit=unit_str,
                        value=raw_v.strip() if isinstance(raw_v, str) else raw_v,
                        report_timestamp=report_ts,
                    )
                )

    return output


def process_sheet(
    sheet_file: Path,
    policy_data: str,
) -> MultiPanelOutput:
    
    with open(sheet_file, "r", encoding="utf-8") as f:
        raw_dump = json.load(f)
    policy = MultiPanelPolicy.model_validate(policy_data)
    return emit_multi_panel_kv(raw_dump, policy)


def run_process(
    source_dir: Path, 
    target_dir: Path, 
    policy_file: Path
) -> list[Path]:
    
    with open(policy_file, "r", encoding="utf-8") as f:
        policy_data = json.load(f)

    outputs: list[Path] = []
    sheet_files = sorted(source_dir.glob("[!_]*.json"))
    for sheet_file in sheet_files:
        emitter_output = process_sheet(sheet_file=sheet_file, policy_data=policy_data)
        emitter_json: str = emitter_output.model_dump_json(indent=2)
        out_path = target_dir / f"{sheet_file.stem}.kv.json"
        out_path.write_text(emitter_json, encoding="utf-8")
        outputs.append(out_path)

    return outputs



def main():
    source_dir = XOUT_DIR / "excel" / "sheet" / "quality"
    target_dir = XOUT_DIR / "excel" / "kv" / "quality"
    policy_file = Path("./scripts/excel/emitter/policy/panel01.json")

    run_process(
        source_dir=source_dir, 
        target_dir=target_dir, 
        policy_file=policy_file
    )


if __name__ == "__main__":
    main()

 