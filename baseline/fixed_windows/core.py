from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd


def fixed_window_segmentation(timestamps: Sequence, window_sec: float) -> List[int]:
    """
    Fixed-time-window baseline.

    Args:
      timestamps: sequence of datetime-like values (will be parsed by pandas)
      window_sec: window size in seconds

    Returns:
      boundaries: cut indices (start index of each new segment) in [0, n]
                 does NOT include 0; caller can build segments with [0]+boundaries+[n]
    """
    if window_sec <= 0:
        raise ValueError("window_sec must be positive")
    ts = pd.to_datetime(pd.Series(list(timestamps)), errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps contains unparseable values")
    if len(ts) == 0:
        return []

    t0 = ts.iloc[0]
    rel = (ts - t0).dt.total_seconds().to_numpy(dtype=float)
    # boundary whenever we cross a new window bucket
    bucket = np.floor(rel / float(window_sec)).astype(int)
    changes = np.where(bucket[1:] != bucket[:-1])[0] + 1
    return changes.astype(int).tolist()

