from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
from requests.compat import chardet


def read_any_file(file_path: str, *, sheet_name: Optional[str] = None) -> pd.DataFrame:
    p = Path(file_path)
    name = p.name.lower()
    suffix = p.suffix.lower()
    suffixes = [s.lower() for s in p.suffixes]

    if ".csv" in suffixes:
        # Auto-detect file encoding
        with open(file_path, 'rb') as file:
            result = chardet.detect(file.read())
            file_encoding = result['encoding']
        # Read with auto-detected encoding
        df_source = pd.read_csv(file_path, encoding=file_encoding, low_memory=False)
        return df_source

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, sheet_name=sheet_name or 0)

    if suffix in {".jsonl", ".jl"} or name.endswith(".jsonl"):
        return pd.read_json(file_path, lines=True)

    if suffix == ".json":
        try:
            df = pd.read_json(file_path)
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            return df
        except ValueError:
            return pd.read_json(file_path, lines=True)

    raise ValueError(f"Unsupported file type: {file_path} (need csv/json/jsonl/xlsx)")


def _value_to_text(v: Any) -> str:
    if v is None:
        return ""
    # Handle pandas NaN / NaT
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass

    # Expand list/dict to JSON string
    if isinstance(v, (dict, list, tuple)):
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)

    s = str(v).strip()
    return s


def preprocess_alerts(
    file_path: str,
    time_col: str,
    *,
    sheet_name: Optional[str] = None,
    drop_invalid_time: bool = True,
    keep_row_index: bool = False,
    joiner: str = " ",
    # -------------------------
    # NEW: group by subject (optional)
    # -------------------------
    group_cols: Optional[List[str]] = None,
    group_dropna: bool = False,
    exclude_group_cols_from_text: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns:
    - groups: List[dict], each dict represents a "subject group" sequence:
        {
          "group_key": <groupby key>,
          "alert_list": List[str],          # sorted by time asc
          "time_list":  List[pd.Timestamp], # 1-to-1 with alert_list
        }
      If group_cols=None, returns a single-element list (group_key="__all__").
    - meta: dict, preprocessing stats (row count, group count, etc.)
    """
    df_raw = read_any_file(file_path, sheet_name=sheet_name)
    n_rows_raw = int(df_raw.shape[0])
    df = df_raw

    if time_col not in df.columns:
        raise KeyError(
            f"time_col '{time_col}' not found in file. Columns sample: {list(df.columns)[:30]}"
        )

    t = pd.to_datetime(df[time_col], errors="coerce", utc=False)
    if t.isna().all():
        t = pd.to_datetime(df[time_col], errors="coerce", unit="s", utc=False)
        if t.isna().all():
            t = pd.to_datetime(df[time_col], errors="coerce", unit="ms", utc=False)

    if drop_invalid_time:
        mask = ~t.isna()
        df = df.loc[mask].copy()
        t = t.loc[mask]

    # Semantic columns: all columns except time_col
    semantic_cols = [c for c in df.columns if c != time_col]
    if group_cols and exclude_group_cols_from_text:
        semantic_cols = [c for c in semantic_cols if c not in set(group_cols)]

    def _build_alert_text(idx: Any, row: pd.Series) -> str:
        vals: List[str] = []
        if keep_row_index:
            # Note: idx must be "original row number" for final mapping back
            try:
                vals.append(str(int(idx)))
            except Exception:
                vals.append(str(idx))
        for c in semantic_cols:
            vals.append(_value_to_text(row[c]))
        vals = [x for x in vals if x != ""]
        return joiner.join(vals)

    groups: List[Dict[str, Any]] = []

    if not group_cols:
        # Fallback: no grouping, output a global group (sorted by time asc)
        sort_idx = t.sort_values(kind="mergesort").index
        df_sorted = df.loc[sort_idx]
        t_sorted = t.loc[sort_idx]

        alert_list = [_build_alert_text(idx, row) for idx, row in df_sorted[semantic_cols].iterrows()]
        time_list = list(t_sorted)

        assert len(alert_list) == len(time_list), "alert_list and time_list length mismatch!"
        groups.append({
            "group_key": "__all__",
            "alert_list": alert_list,
            "time_list": time_list,
        })
    else:
        # Group by subject: sort each group by time asc
        # Note: segmentation is NOT done here, only grouping + sorting within group.
        gb = df.groupby(list(group_cols), dropna=not group_dropna, sort=False)
        for gkey, df_g in gb:
            # Sort within group
            idx_g = df_g.index
            t_g = t.loc[idx_g]
            sort_idx = t_g.sort_values(kind="mergesort").index
            df_g_sorted = df.loc[sort_idx]
            t_g_sorted = t.loc[sort_idx]

            alert_list = [_build_alert_text(idx, row) for idx, row in df_g_sorted[semantic_cols].iterrows()]
            time_list = list(t_g_sorted)
            if len(alert_list) == 0:
                continue
            groups.append({
                "group_key": gkey,
                "alert_list": alert_list,
                "time_list": time_list,
            })

    meta = {
        "file_path": str(file_path),
        "time_col": time_col,
        "n_rows_raw": n_rows_raw,
        "n_rows_kept": int(df.shape[0]),
        "drop_invalid_time": bool(drop_invalid_time),
        "keep_row_index": bool(keep_row_index),
        "joiner": joiner,
        "group_cols": list(group_cols) if group_cols else None,
        "group_dropna": bool(group_dropna),
        "exclude_group_cols_from_text": bool(exclude_group_cols_from_text),
        "n_groups": int(len(groups)),
    }

    return groups, meta


def _make_test_records() -> List[Dict[str, Any]]:
    return [
        {
            "Timestamp": "2022-01-02 10:00:03",
            "SignatureID": 1001,
            "SignatureText": "ET SCAN Potential SSH Scan",
            "Proto": 6,
            "ExtIP": "extip3",
            "ExtPort": 55555,
            "IntIP": "intip7",
            "IntPort": 22,
            "AlertCount": 5,
        },
        {
            "Timestamp": "2022-05-02 10:00:01",
            "SignatureID": 2002,
            "SignatureText": "ET DNS Known suspicious domain lookup",
            "Proto": 17,
            "ExtIP": "extip1",
            "ExtPort": -1,
            "IntIP": "intip2",
            "IntPort": 53,
            "AlertCount": 1,
        },
        {
            "Timestamp": "2022-01-02 10:00:02",
            "SignatureID": 1001,
            "SignatureText": "ET SCAN Potential SSH Scan",
            "Proto": 6,
            "ExtIP": "extip2",
            "ExtPort": 44444,
            "IntIP": "intip7",
            "IntPort": 22,
            "AlertCount": 3,
        },
    ]


def _write_test_files(out_dir: Path, records: List[Dict[str, Any]]) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "test_alerts.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)

    json_path = out_dir / "test_alerts.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    jsonl_path = out_dir / "test_alerts.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    xlsx_path = out_dir / "test_alerts.xlsx"
    pd.DataFrame(records).to_excel(xlsx_path, index=False)

    return {
        "csv": str(csv_path),
        "json": str(json_path),
        "jsonl": str(jsonl_path),
        "xlsx": str(xlsx_path),
    }


def _verify_output(alert_list: List[str], ts_list: List[pd.Timestamp]) -> None:
    assert len(alert_list) == len(ts_list) and len(ts_list) > 0
    assert all(ts_list[i] <= ts_list[i + 1] for i in range(len(ts_list) - 1)), "Timestamps not sorted!"

    print("First two (timestamp, alert_text) pairs:")
    for i in range(min(2, len(ts_list))):
        print("  -", ts_list[i], alert_list[i])


if __name__ == "__main__":
    base_dir = Path("./_tmp_testdata")
    records = _make_test_records()
    paths = _write_test_files(base_dir, records)

    print("Generated test files:")
    for k, v in paths.items():
        print(f"  {k}: {v}")

    time_col = "Timestamp"

    for fmt, fp in paths.items():
        print("\n==============================")
        print(f"Testing format: {fmt}  file: {fp}")
        groups, meta = preprocess_alerts(fp, time_col=time_col)

        print("Meta:", meta)
        assert len(groups) == 1
        g = groups[0]
        alert_list, ts_list = g["alert_list"], g["time_list"]

        print("Sorted timestamps:")
        for t in ts_list:
            print(" ", t)

        _verify_output(alert_list, ts_list)

    print("\nAll tests passed.")
