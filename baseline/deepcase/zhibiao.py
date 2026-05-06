"""
DeepCASE metrics calculation script - using sklearn's Homogeneity Score
"""
import argparse
import math
import numpy as np
import pandas as pd
from sklearn.metrics import homogeneity_score
from pathlib import Path


def compute_metrics(df: pd.DataFrame,
                    cluster_col: str = "deepcase_cluster",
                    label_col: str = "gt_label",
                    noise_label: int = -1):

    print(f"Computing metrics... (using sklearn.homogeneity_score)\n")

    N = len(df)
    R = int((df[cluster_col] == noise_label).sum())
    C = N - R
    P = int(df[df[cluster_col] != noise_label][cluster_col].nunique())

    coverage = (N - R) / N if N > 0 else 0.0

    # ====================== Filter valid samples ======================
    valid_df = df[df[cluster_col] != noise_label].copy()

    y_true = valid_df[label_col].astype(str).values   # Convert to string to avoid type issues
    y_pred = valid_df[cluster_col].astype(int).values

    # ====================== Compute metrics ======================

    # 1. Overall Purity (weighted)
    purities = []
    for cid in np.unique(y_pred):
        mask = (y_pred == cid)
        if np.sum(mask) > 0:
            purity = pd.Series(y_true[mask]).value_counts().max() / np.sum(mask)
            purities.append(purity)
    overall_purity = np.mean(purities) if purities else 0.0

    # 2. Homogeneity Score (using sklearn)
    hs_score = homogeneity_score(y_true, y_pred) if len(y_true) > 0 else 0.0

    # 3. Perfect Purity Rate
    perfect_rate = np.mean([
        len(np.unique(y_true[y_pred == cid])) == 1
        for cid in np.unique(y_pred)
    ]) if len(y_pred) > 0 else 0.0

    # 4. Other metrics
    avg_cluster_size = C / P if P > 0 else 0.0
    Q = math.ceil(avg_cluster_size * (1 - hs_score))
    reviewed_alerts = P * Q + R
    workload_reduction = 1 - (reviewed_alerts / N) if N > 0 else 0.0

    # ====================== Output ======================
    metrics = {
        "Alerts (N)": N,
        "Clusters (P)": P,
        "Noise/Unclustered (R)": R,
        "Coverage": round(coverage, 4),
        "Homogeneity_Score (HS)": round(hs_score, 4),
        "Overall_Purity": round(overall_purity, 4),
        "Perfect_Purity_Rate": round(perfect_rate, 4),
        "Avg_Cluster_Size": round(avg_cluster_size, 3),
        "Sampling_Q": Q,
        "Reviewed_Alerts": reviewed_alerts,
        "Workload_Reduction": round(workload_reduction, 4),
    }

    print("=" * 85)
    print("DeepCASE Final Metrics")
    print("=" * 85)
    for k, v in metrics.items():
        print(f"{k:30}: {v}")
    print("=" * 85)

    return metrics


# ========================== Main ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute DeepCASE metrics")
    parser.add_argument("--input", "-i", type=str, default="deepcase_alert_clusters.csv",
                        help="Input CSV file with cluster results")
    parser.add_argument("--output", "-o", type=str, default="deepcase_metrics_final.csv",
                        help="Output CSV file for metrics")
    args = parser.parse_args()

    # ==================== Load file ====================
    df = pd.read_csv(args.input, encoding='utf-8-sig')
    print(f"Loaded: {args.input} | {len(df)} records")

    # ==================== Compute metrics ====================
    metrics = compute_metrics(
        df=df,
        cluster_col="deepcase_cluster",   # Your cluster column name
        label_col="gt_label",             # Ground truth label column
        noise_label=-1
    )

    # Save results
    pd.DataFrame([metrics]).to_csv(args.output, index=False, encoding='utf-8-sig')
    print(f"\nMetrics saved to: {args.output}")