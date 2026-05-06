from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _normalize_td_str(s: str | None) -> str | None:
    if s is None:
        return None
    return re.sub(r"(\d+)\s*H\b", r"\1h", s, flags=re.IGNORECASE)


# =========================
# Segment summary utils
# =========================
def summarize_segments(
    segments: Sequence[Sequence[Any]],
    sorted_ts: Optional[pd.Series] = None,
    *,
    group_key: Any = None,
    include_time: bool = True,
) -> List[Dict[str, Any]]:
    sizes = [len(s) for s in segments]
    edges = np.cumsum([0] + sizes)

    rows: List[Dict[str, Any]] = []
    for i, sz in enumerate(sizes):
        a = int(edges[i])
        b = int(edges[i + 1]) - 1

        t0 = None
        t1 = None
        if include_time and sorted_ts is not None and len(sorted_ts) > 0:
            try:
                if 0 <= a < len(sorted_ts):
                    t0 = sorted_ts.iloc[a]
                if 0 <= b < len(sorted_ts):
                    t1 = sorted_ts.iloc[b]
            except Exception:
                t0, t1 = None, None

        rows.append({
            "group_key": group_key,
            "segment_in_group": i,
            "segment_len": sz,
            "t_start": t0,
            "t_end": t1,
        })
    return rows


def print_group_segments(
    group_key: Any,
    segments: Sequence[Sequence[Any]],
    debug: Dict[str, Any],
    *,
    max_segments: int = 20,
    show_param: bool = True,
    show_time: bool = True,
    show_lengths: bool = True,
) -> None:
    lens = [len(s) for s in segments]
    ts_sorted = debug.get("sorted_ts")

    if show_param:
        print(f"\n[Group] key={group_key}")
        print(
            "  "
            f"n_alerts={debug.get('n_alerts')}  "
            f"n_bins={debug.get('n_bins')}  "
            f"n_cuts={debug.get('n_cuts')}  "
            f"n_segments={len(segments)}"
        )
        print(
            "  params: "
            f"bin_size_used={debug.get('bin_size_used')} (auto={debug.get('auto_bin_used')})  "
            f"smooth_window_used={debug.get('smooth_window_used')}  "
            f"valley_prominence_used={debug.get('valley_prominence_used')}  "
            f"valley_max_quantile_used={debug.get('valley_max_quantile_used')}  "
            f"low_density_quantile={debug.get('low_density_quantile', 'NA')}  "
            f"min_low_bins={debug.get('min_low_bins', 'NA')}  "
            f"min_segment_len={debug.get('min_segment_len', 'NA')}  "
            f"enforce_range={debug.get('enforce_segment_range')}"
        )

    if show_lengths:
        print(f"  segment_lens(head)={lens[:max_segments]}{' ...' if len(lens) > max_segments else ''}")

    if show_time and ts_sorted is not None and len(ts_sorted) > 0:
        rows = summarize_segments(segments, ts_sorted, group_key=group_key, include_time=True)
        for r in rows[:max_segments]:
            print(
                f"  - seg#{r['segment_in_group']:03d}  "
                f"len={r['segment_len']:4d}  "
                f"time=[{r['t_start']} -> {r['t_end']}]"
            )
        if len(rows) > max_segments:
            print(f"  ... ({len(rows) - max_segments} more segments omitted)")