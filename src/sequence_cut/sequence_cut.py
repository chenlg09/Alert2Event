from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import find_peaks
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


def segment_by_density_findpeaks(
        alert_list: Sequence[Any],
        time_list: Sequence[Any],
        *,
        alpha_window: int = 3,
        smooth_window: int = 5,
        valley_prominence: float = 0.6,
        find_peaks_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    """
    Improved version:
    1. Compute density and cut points based on deduplicated data.
    2. Map cut points back to original sequence indices.
    3. Return segmentation results based on the original sequence (including duplicates).
    """
    if len(alert_list) != len(time_list):
        raise ValueError("alert_list and time_list must have same length")
    if len(alert_list) == 0:
        return [], {}

    ts_series = pd.to_datetime(pd.Series(time_list), errors="coerce")
    sorted_orig_indices = np.argsort(ts_series.values, kind="mergesort")

    ts_sorted_full = ts_series.iloc[sorted_orig_indices].reset_index(drop=True)
    alerts_sorted_full = [alert_list[i] for i in sorted_orig_indices]

    keep_mask = ~ts_sorted_full.duplicated(keep="first")
    ts_unique = ts_sorted_full[keep_mask].reset_index(drop=True)
    alerts_unique = [alerts_sorted_full[i] for i in range(len(alerts_sorted_full)) if keep_mask.iloc[i]]
    unique_to_original_map = np.where(keep_mask)[0]

    if len(ts_unique) < 2:
        return [alerts_sorted_full], {
            "sorted_ts": ts_sorted_full,
            "method": "single_segment_fallback",
            "n_alerts_original": len(alert_list)
        }

    t_sec = (ts_unique - ts_unique.iloc[0]).dt.total_seconds().to_numpy()
    delta_t = np.diff(t_sec)
    delta_t[delta_t <= 0] = 1e-6

    density_raw = 1.0 / (1 + delta_t)
    smooth_density = pd.Series(density_raw).rolling(window=1, center=True, min_periods=1).mean().values

    def compute_stable_alpha(delta_t, window=3):
        r_list = []
        n = len(delta_t)
        for i in range(n):
            l = max(0, i - window)
            r = min(n, i + window + 1)
            mu = np.mean(delta_t[l:r])
            ri = delta_t[i] / (mu + 1e-8)
            r_list.append(ri)
        return np.percentile(r_list, 95), np.array(r_list)

    alpha, _ = compute_stable_alpha(delta_t, window=alpha_window)

    def detect_events(dts, smooth_density, alpha_val, window=3):
        bounds = []
        n = len(smooth_density)
        for i in range(1, n - 1):
            is_valley = (smooth_density[i] < smooth_density[i - 1]) and (smooth_density[i] < smooth_density[i + 1])
            l = max(0, i - window)
            r = min(n, i + window + 1)
            mu = np.mean(dts[l:r])
            is_big = dts[i] > alpha_val * mu
            if is_valley and is_big:
                bounds.append(i)
        return bounds

    bound_idx_unique = detect_events(delta_t, smooth_density, alpha, window=alpha_window)

    cut_indices_original = []
    for idx_in_unique in bound_idx_unique:
        target_unique_pos = idx_in_unique + 1
        if target_unique_pos < len(unique_to_original_map):
            orig_pos = unique_to_original_map[target_unique_pos]
            cut_indices_original.append(orig_pos)

    cut_indices_original = sorted(set(cut_indices_original))
    edges = [0] + cut_indices_original + [len(alerts_sorted_full)]
    segments = [alerts_sorted_full[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]

    density_full = 1.0 / (1.0 + np.diff((ts_sorted_full - ts_sorted_full.iloc[0]).dt.total_seconds()))

    debug = {
        "sorted_ts": ts_sorted_full,
        "delta_t": delta_t,
        "density": density_raw,
        "alpha": float(alpha),
        "bound_idx_in_delta": bound_idx_unique,
        "cut_indices": cut_indices_original,
        "cut_times": [ts_sorted_full.iloc[c] for c in cut_indices_original],
        "n_alerts": len(alerts_sorted_full),
        "n_alerts_unique": len(alerts_unique),
        "n_cuts": len(cut_indices_original),
        "segment_lens": [len(s) for s in segments],
        "method": "stable_alpha_local_peak_mapped",
        "bin_centers": ts_unique.iloc[1:].values,
        "counts": density_raw,
        "smooth": smooth_density,
    }

    print(
        f"[Stable Alpha] α={alpha:.3f} | Detected {len(bound_idx_unique)} boundaries | Split into {len(segments)} events | Original size={len(alerts_sorted_full)}")

    return segments, debug


if __name__ == "__main__":
    import os

    from src.sequence_cut.utils import (
        print_group_segments,
        save_density_plot,
        save_group_segmentation_figure,
        make_demo_grouped_data
    )
    demo_groups = make_demo_grouped_data(seed=7)
    out_dir = "demo_group_plots"
    os.makedirs(out_dir, exist_ok=True)

    for gkey, (alert_list, time_list) in demo_groups.items():
        segments_2d, debug = segment_by_density_findpeaks(
            alert_list, time_list,
            alpha_window=3,
            smooth_window=5
        )

        print(f"\n===== DEMO GROUP: {gkey} =====")
        print(f"Total alerts: {len(alert_list)}  Segments: {len(segments_2d)}")
        print_group_segments(gkey, segments_2d, debug, max_segments=20)

        out_png = os.path.join(out_dir, f"group_{gkey}.png")
        save_group_segmentation_figure(
            segments_2d, debug,
            group_key=gkey,
            out_path=out_png,
            dpi=220
        )
        print(f"[OK] saved group plot: {out_png}")

        out_den = os.path.join(out_dir, f"group_{gkey}_density.png")
        save_density_plot(debug, out_path=out_den, title=f"Alert density ({gkey})")
        print(f"[OK] saved density plot: {out_den}")

    print(f"\nAll demo plots saved to: {out_dir}/")