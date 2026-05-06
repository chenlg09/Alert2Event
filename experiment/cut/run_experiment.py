import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is importable
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[2]
for _p in [str(_PROJECT_ROOT), str(_PROJECT_ROOT / "src")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiment.cut.io_adapters import load_unified_csv
from src.sequence_cut.sequence_cut import (
    segment_by_density_findpeaks,
)

OUT_DIR_BASE = "outputs"

# =========================
# Utility functions
# =========================
def _build_alert_objects(df_group_sorted):
    alerts = [{"row_index": int(idx), "ts": ts} for idx, ts in zip(df_group_sorted.index, df_group_sorted["ts"])]
    return alerts, df_group_sorted["ts"].tolist()


def _extract_boundaries_from_segments(n, segments):
    boundaries = np.zeros(n, dtype=int)
    idx = 0
    for seg in segments:
        if len(seg) > 0:
            boundaries[idx] = 1
            idx += len(seg)
    return boundaries


# =========================
# Single group run logic
# =========================
def run_single_group(df_group, group_name, exp_config):
    method = exp_config["method"]
    suffix = exp_config["suffix"]
    label = exp_config["label"]
    out_dir_base = exp_config["out_dir_base"]

    # Output directory: outputs/custom_filename/method_suffix/group/
    input_name = Path(exp_config["input_csv"]).stem
    exp_out_dir = Path(out_dir_base) / input_name / f"{method}_{suffix}" / str(group_name)
    exp_out_dir.mkdir(parents=True, exist_ok=True)

    # Print output path
    print(f"\n[RUN] {label} | Group={group_name}")
    print(f"[OUTPUT] {exp_out_dir.resolve()}")

    df = df_group.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)

    if "gt_boundary" not in df.columns:
        df["gt_boundary"] = 0
        if "gt_label" in df.columns:
            labels = df["gt_label"].values
            change_indices = np.where(labels[1:] != labels[:-1])[0] + 1
            df.loc[change_indices, "gt_boundary"] = 1
            df.loc[0, "gt_boundary"] = 1

    alerts, times = _build_alert_objects(df)
    if len(alerts) == 0:
        print(f"[SKIP] Empty alerts for {group_name}")
        return None

    try:
        segments, debug = segment_by_density_findpeaks(alerts, times, alpha_window=3)
    except Exception as e:
        print(f"[ERROR] Segmentation failed for {group_name}: {e}")
        return None

    pred_boundary_array = _extract_boundaries_from_segments(len(df), segments)
    df["pred_boundary"] = pred_boundary_array

    y_true = df["gt_boundary"].values
    y_pred = df["pred_boundary"].values
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    df.to_csv(exp_out_dir / "data_with_pred_boundaries.csv", index=False)

    print(f"\n[RESULTS] {label} | Group: {group_name}")
    print("-" * 50)
    print(f"{'TP':<5} {'FP':<5} {'FN':<5} {'Prec':<8} {'Rec':<8} {'F1':<8}")
    print("-" * 50)
    print(f"{int(tp):<5} {int(fp):<5} {int(fn):<5} {precision:<8.4f} {recall:<8.4f} {f1:<8.4f}")
    print("-" * 50)

    summary = {
        "experiment": label,
        "group": str(group_name),
        "metrics": {
            "TP": int(tp), "FP": int(fp), "FN": int(fn),
            "precision": precision, "recall": recall, "f1": f1
        }
    }
    with open(exp_out_dir / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    return summary


# =========================
# Single exp run
# =========================
def run_experiment(exp_config):
    input_csv_path = Path(exp_config["input_csv"])

    # Remove auto-download logic, only check if file exists
    if not input_csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_csv_path}")

    print(f"\n[START EXPERIMENT] {exp_config['label']}")
    print(f"[INPUT] {input_csv_path}")

    df = load_unified_csv(str(input_csv_path)).copy()
    df["ts"] = pd.to_datetime(df["ts"])
    if "group" not in df.columns:
        df["group"] = "ALL"

    groups = df["group"].unique()
    all_summaries = []

    for gkey in groups:
        gdf = df[df["group"] == gkey]
        summary = run_single_group(gdf, gkey, exp_config)
        if summary:
            all_summaries.append(summary)

    if all_summaries:
        metrics_df = pd.DataFrame([s['metrics'] for s in all_summaries])
        macro_precision = metrics_df["precision"].mean()
        macro_recall = metrics_df["recall"].mean()
        macro_f1 = metrics_df["f1"].mean()

        print(f"\n[MACRO SUMMARY]")
        print(f"Precision: {macro_precision:.4f}, Recall: {macro_recall:.4f}, F1: {macro_f1:.4f}")


# =========================
# CLI entry point
# =========================
def main():
    parser = argparse.ArgumentParser(description="Run alert segmentation experiments.")

    parser.add_argument("--input-csv", type=str, required=True, help="Path to the input CSV file")
    parser.add_argument("--out-dir", type=str, default=OUT_DIR_BASE, help="Output directory")

    args = parser.parse_args()

    exp_config = {
        "input_csv": args.input_csv,
        "method": "density_delta_t",
        "label": "detaT",
        "suffix": "detaT",
        "out_dir_base": args.out_dir
    }

    print(f"Start: {args.input_csv}")
    run_experiment(exp_config)
    print("Done.")


if __name__ == "__main__":
    main()