from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class BoundaryPRF:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    median_abs_err_sec: Optional[float]
    mean_abs_err_sec: Optional[float]


def _to_sec(ts: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(ts)
    t0 = ts.iloc[0]
    return (ts - t0).dt.total_seconds().to_numpy()


def segment_edges_from_pred_segment_id(pred_seg_id: np.ndarray) -> np.ndarray:
    """
    pred_seg_id: Predicted segment ID for each record (0..K-1), length=N
    Returns: Boundary index array (cut points k, meaning [0:k) and [k:...) boundary), excluding 0 and N
    """
    if len(pred_seg_id) == 0:
        return np.array([], dtype=int)
    changes = np.where(pred_seg_id[1:] != pred_seg_id[:-1])[0] + 1
    return changes.astype(int)


def match_boundaries_with_tolerance(
    gt_times_sec: np.ndarray,
    pred_times_sec: np.ndarray,
    tol_sec: float,
) -> Tuple[int, int, int, List[float]]:
    """
    One-to-one nearest match: pred->gt, if distance<=tol counts as TP.
    Returns: tp, fp, fn, abs_errs_sec (TP only)
    """
    gt_times_sec = np.asarray(gt_times_sec, dtype=float)
    pred_times_sec = np.asarray(pred_times_sec, dtype=float)

    if gt_times_sec.size == 0 and pred_times_sec.size == 0:
        return 0, 0, 0, []
    if gt_times_sec.size == 0:
        return 0, int(pred_times_sec.size), 0, []
    if pred_times_sec.size == 0:
        return 0, 0, int(gt_times_sec.size), []

    gt_used = np.zeros(gt_times_sec.size, dtype=bool)
    abs_errs: List[float] = []
    tp = 0
    fp = 0

    # Insert 0 at the beginning of predicted boundaries to ensure first GT boundary matches predicted
    pred_times_sec = np.insert(pred_times_sec, 0, 0)

    # Compare first GT boundary with predicted boundary match
    if abs(gt_times_sec[0] - pred_times_sec[0]) <= tol_sec:
        tp += 1
        gt_used[0] = True
        abs_errs.append(abs(gt_times_sec[0] - pred_times_sec[0]))

    # Match remaining predicted boundaries
    for p in pred_times_sec[1:]:  # Starting from second predicted boundary
        idx = int(np.argmin(np.abs(gt_times_sec - p)))
        d = float(abs(gt_times_sec[idx] - p))
        if d <= tol_sec and (not gt_used[idx]):
            tp += 1
            gt_used[idx] = True
            abs_errs.append(d)
        else:
            fp += 1

    fn = int((~gt_used).sum())
    return tp, fp, fn, abs_errs


def boundary_prf(
    df_sorted: pd.DataFrame,
    *,
    time_col: str,
    pred_seg_col: str,
    gt_boundary_col: Optional[str] = None,
    tol_sec: float = 60.0,
) -> BoundaryPRF:
    """
    For “boundary ground truth” case:
    - df_sorted[gt_boundary_col] is bool or 0/1, indicating if this record is a phase/event boundary (boundary suggested at segment start)
    - pred_seg_col is predicted segment ID (per record)
    """
    ts = pd.to_datetime(df_sorted[time_col])
    t_sec = _to_sec(ts)

    pred_seg_id = df_sorted[pred_seg_col].to_numpy()
    pred_edge_idx = segment_edges_from_pred_segment_id(pred_seg_id)
    pred_edge_times = t_sec[pred_edge_idx] if pred_edge_idx.size else np.array([], dtype=float)

    if gt_boundary_col is None:
        # No GT boundary, return empty (upper level decides whether to skip)
        return BoundaryPRF(0, 0, 0, np.nan, np.nan, np.nan, None, None)

    gt_mask = df_sorted[gt_boundary_col].astype(bool).to_numpy()
    gt_edge_times = t_sec[gt_mask] if gt_mask.any() else np.array([], dtype=float)

    tp, fp, fn, abs_errs = match_boundaries_with_tolerance(gt_edge_times, pred_edge_times, tol_sec)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    med = float(np.median(abs_errs)) if abs_errs else None
    mean = float(np.mean(abs_errs)) if abs_errs else None
    return BoundaryPRF(tp, fp, fn, precision, recall, f1, med, mean)


def segment_purity(
    df_sorted: pd.DataFrame,
    *,
    pred_seg_col: str,
    gt_label_col: str,
    ignore_label: Optional[str] = None,
) -> float:
    """
    For “per-record label ground truth” (each record has a phase/event label)
    Segment purity = majority class ratio per segment, weighted average by segment length
   """
    if gt_label_col not in df_sorted.columns:
        return float("nan")

    df = df_sorted[[pred_seg_col, gt_label_col]].copy()
    if ignore_label is not None:
        df = df[df[gt_label_col] != ignore_label]

    if len(df) == 0:
        return float("nan")

    total = len(df)
    purity_sum = 0.0
    for seg_id, g in df.groupby(pred_seg_col, sort=True):
        counts = g[gt_label_col].value_counts(dropna=False)
        majority = int(counts.iloc[0]) if len(counts) else 0
        purity_sum += (majority / len(g)) * len(g)

    return purity_sum / total


def segment_count_error(
    df_sorted: pd.DataFrame,
    *,
    pred_seg_col: str,
    gt_label_col: Optional[str] = None,
) -> Dict[str, float]:
    """
    Optional: If per-record GT label exists, GT segment count can be estimated from label change count (rough)
    """
    pred_k = int(df_sorted[pred_seg_col].nunique())
    out = {"pred_segments": float(pred_k)}

    if gt_label_col and gt_label_col in df_sorted.columns:
        gt = df_sorted[gt_label_col].astype(str).to_numpy()
        gt_edges = int(np.sum(gt[1:] != gt[:-1]))
        gt_k = gt_edges + 1 if len(gt) else 0
        out["gt_segments_estimated"] = float(gt_k)
        out["segment_count_abs_error"] = float(abs(pred_k - gt_k))
    return out
