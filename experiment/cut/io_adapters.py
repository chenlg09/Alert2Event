from __future__ import annotations
from typing import Optional
import pandas as pd


def load_unified_csv(path: str) -> pd.DataFrame:
    """
    Unified format CSV:
      ts, group(optional), alert_id(optional), gt_label(optional), gt_boundary(optional)
    """
    df = pd.read_csv(path)
    if "ts" not in df.columns:
        raise ValueError("CSV must contain column: ts")
    df["ts"] = pd.to_datetime(df["ts"], errors="raise")
    if "group" not in df.columns:
        df["group"] = "ALL"
    return df


def example_adapter_ton_iot_events(raw_csv_path: str) -> pd.DataFrame:
    """
    This is an example adapter. You need to adjust the mapping based on actual column names in ToN_IoT.
    Target: Output unified format df with ts/group/gt_label or gt_boundary.
    """

    df = pd.read_csv(raw_csv_path)
    # TODO: Adjust based on actual column names:
    # Assuming original columns: 'ts' timestamp, 'src_ip' source, 'event' event name, 'is_boundary' boundary
    rename_map = {
        "ts": "ts",
        "src_ip": "group",
        "event": "gt_label",
        "is_boundary": "gt_boundary",
    }
    for k, v in rename_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})
    if "group" not in df.columns:
        df["group"] = "ALL"
    df["ts"] = pd.to_datetime(df["ts"], errors="raise")
    keep = [c for c in ["ts", "group", "gt_label", "gt_boundary"] if c in df.columns]
    return df[keep].copy()
