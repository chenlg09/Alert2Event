from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class AlertLabelOutputs:
    """Output for each alert's segment and cluster labels."""

    df_alerts: pd.DataFrame
    df_source_labeled: pd.DataFrame | None


def _ensure_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def split_row_index(
    alert: Any,
    *,
    joiner: str = "\t",
) -> Tuple[int, str]:
    """Parse alert string produced by preprocess_alerts(keep_row_index=True).

    Format: "<row_index><joiner><rest>"
    - Returns row_index=-1 if parsing fails.
    """
    s = "" if alert is None else str(alert)
    if not s:
        return -1, ""

    # Split only first segment to avoid joiner in later fields
    parts = s.split(joiner, 1)
    if len(parts) != 2:
        return -1, s.strip()

    head, tail = parts[0].strip(), parts[1].strip()
    try:
        rid = int(head)
    except Exception:
        rid = -1
    return rid, tail


def strip_row_index_prefix(alert: Any, *, joiner: str = "\t") -> str:
    """Remove row_index prefix to avoid affecting embedding."""
    _, txt = split_row_index(alert, joiner=joiner)
    # Replace joiner with space to avoid TAB affecting model tokenization
    return txt.replace(joiner, " ").strip()


def build_per_alert_table(
    *,
    segments_2d: Sequence[Sequence[Any]],
    labels: np.ndarray,
    probabilities: np.ndarray | None = None,
    outlier_scores: np.ndarray | None = None,
    sorted_timestamps: Sequence[Any] | None = None,
    joiner: str = "\t",
) -> pd.DataFrame:
    """Expand segment-level labels to alert-level label table."""
    seg_sizes = [len(s) for s in segments_2d]
    n_segs = len(seg_sizes)
    if labels.shape[0] != n_segs:
        raise ValueError(f"labels length mismatch: labels={labels.shape[0]} segments={n_segs}")

    flat_alerts: List[Any] = [a for seg in segments_2d for a in seg]
    n_alerts = len(flat_alerts)

    seg_idx_per_alert = np.repeat(np.arange(n_segs, dtype=np.int32), seg_sizes)
    lab_per_alert = np.repeat(labels.astype(np.int32), seg_sizes)

    if probabilities is None:
        prob_per_alert = np.zeros((n_alerts,), dtype=np.float32)
    else:
        prob_per_alert = np.repeat(probabilities.astype(np.float32), seg_sizes)

    if outlier_scores is None:
        out_per_alert = np.zeros((n_alerts,), dtype=np.float32)
    else:
        out_per_alert = np.repeat(outlier_scores.astype(np.float32), seg_sizes)

    row_index_list: List[int] = []
    alert_text_list: List[str] = []
    for a in flat_alerts:
        rid, txt = split_row_index(a, joiner=joiner)
        row_index_list.append(rid)
        alert_text_list.append(txt)

    if sorted_timestamps is None:
        ts_list = [""] * n_alerts
    else:
        # Safe alignment (truncate/pad when length mismatch)
        ts_list = list(sorted_timestamps)
        if len(ts_list) < n_alerts:
            ts_list = ts_list + [""] * (n_alerts - len(ts_list))
        elif len(ts_list) > n_alerts:
            ts_list = ts_list[:n_alerts]

    df = pd.DataFrame(
        {
            "row_index": row_index_list,
            "timestamp_sorted": [str(x) for x in ts_list],
            "segment_index": seg_idx_per_alert.astype(int),
            "cluster_label": lab_per_alert.astype(int),
            "cluster_probability": prob_per_alert.astype(float),
            "cluster_outlier_score": out_per_alert.astype(float),
            "alert_text": alert_text_list,
        }
    )
    return df


def write_alert_label_outputs(
    *,
    run_dir: Path,
    df_source: pd.DataFrame,
    time_col: str,
    df_alerts: pd.DataFrame,
    alerts_csv_name: str = "alerts_with_cluster_labels.csv",
    source_csv_name: str = "source_with_cluster_labels.csv",
) -> AlertLabelOutputs:
    """Save:
    1) Labeled alert table sorted by time (df_alerts)
    2) Original table with labels merged back (by row_index)
    """
    alerts_csv_path = run_dir / alerts_csv_name
    _ensure_dir(alerts_csv_path)
    df_alerts.to_csv(alerts_csv_path, index=False, encoding="utf-8-sig")

    # Merge back to source table (keep all original rows; non-clustered rows have NaN cluster_label)
    df_src = df_source.copy()
    if "row_index" not in df_src.columns:
        df_src = df_src.reset_index(drop=False).rename(columns={"index": "row_index"})

    df_map = df_alerts[[
        "row_index",
        "segment_index",
        "cluster_label",
        "cluster_probability",
        "cluster_outlier_score",
    ]].drop_duplicates("row_index", keep="last")

    df_src_labeled = df_src.merge(df_map, on="row_index", how="left")

    # Also put timestamp_sorted next to original timestamp for alignment check
    if time_col in df_src_labeled.columns and "timestamp_sorted" in df_alerts.columns:
        # Do not overwrite original field, keep both
        pass

    source_csv_path = run_dir / source_csv_name
    _ensure_dir(source_csv_path)
    df_src_labeled.to_csv(source_csv_path, index=False, encoding="utf-8-sig")

    return AlertLabelOutputs(df_alerts=df_alerts, df_source_labeled=df_src_labeled)
