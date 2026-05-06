# run_deepcase_baseline.py
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import torch

# --- DeepCASE imports ---
try:
    from deepcase.module import DeepCASE
    from deepcase.preprocessing.preprocessor import Preprocessor
except Exception as e:
    raise RuntimeError(
        "Failed to import deepcase. Please unzip deepcase.zip in your project root or install via pip install -e.\n"
        f"Original error: {e}"
    )


# -----------------------------
# Utilities
# -----------------------------
def pick_first_existing_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def read_table(path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    if str(path).lower().endswith(".csv"):
        return pd.read_csv(path, encoding="gbk")
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet_name)
    raise ValueError(f"Unsupported file type: {path}")


def to_unix_seconds(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts, errors="coerce")
    return (dt.view("int64") / 1e9).astype("float64")


def build_deepcase_dataframe(
    df_src: pd.DataFrame,
    *,
    time_col: str,
    event_col: Optional[str],
    machine_col: Optional[str],
    default_machine: str = "global",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Return:
      df_dc: DataFrame with row_index/timestamp/event/machine (valid time rows only)
      meta : dictionary of used columns and metadata
    """
    df = df_src.reset_index(drop=False).rename(columns={"index": "row_index"})

    if time_col not in df.columns:
        raise ValueError(f"time_col='{time_col}' not found in columns: {list(df.columns)[:30]}...")

    # Auto-detect event column if not specified
    if event_col is None:
        event_col = pick_first_existing_col(df, [
            "SignatureText", "Signature", "signature", "Sig", "Rule", "rule", "RuleName",
            "alert", "Alert", "Message", "msg", "event"
        ])

    # Auto-detect machine column if not specified
    if machine_col is None:
        fallback_col = "machine"
        if fallback_col in df.columns:
            fallback_col = "_machine"
        df.loc[:, fallback_col] = "machine_0"
        machine_col = fallback_col

    # Fallback event: concatenate all other fields
    if event_col is None:
        other_cols = [c for c in df.columns if c not in (time_col, "row_index")]
        df["_event_fallback"] = (
            df[other_cols].astype(str)
              .replace("nan", "")
              .apply(lambda r: " ".join([x for x in r.values if x and x != "None"]), axis=1)
        )
        event_col = "_event_fallback"

    if machine_col is None:
        df["_machine_fallback"] = default_machine
        machine_col = "_machine_fallback"

    df["timestamp"] = to_unix_seconds(df[time_col])
    df = df[~df["timestamp"].isna()].copy()

    df_dc = pd.DataFrame({
        "row_index": df["row_index"].astype(int),
        "timestamp": df["timestamp"].astype(float),
        "event": df[event_col].astype(str),
        "machine": df[machine_col].astype(str),
    })

    meta = {
        "time_col": time_col,
        "event_col": event_col,
        "machine_col": machine_col,
        "n_rows_total": int(df_src.shape[0]),
        "n_rows_valid_time": int(df_dc.shape[0]),
    }
    return df_dc, meta


def save_mapping_json(mapping: Dict[int, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f, ensure_ascii=False, indent=2)


# -----------------------------
# Evaluation Metrics
# -----------------------------
def _log_comb(n: int, k: int) -> float:
    from math import lgamma
    if k < 0 or k > n:
        return float("-inf")
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def _hit_prob(m: int, h: int, k: int) -> float:
    """Probability of hitting at least one high-risk alert in k samples"""
    if k <= 0:
        return 0.0
    if h <= 0:
        return 0.0
    if h >= m:
        return 1.0
    k = min(k, m)
    if k > (m - h):
        return 1.0
    log_p0 = _log_comb(m - h, k) - _log_comb(m, k)
    p0 = math.exp(log_p0) if log_p0 > -745 else 0.0
    return 1.0 - p0


def min_k_for_theta(m, h, theta, dynamic_q=None):
    """Compute minimum k to achieve target detection probability theta"""
    if dynamic_q is not None:
        k = max(1, int(np.ceil((m * h) / theta))) * dynamic_q
    else:
        k = int(np.ceil((m * h) / theta))
    return k


def homogeneity_score_simple(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Homogeneity score: 1 - H(C|K)/H(C)"""
    y_true = pd.Series(y_true).astype("category").cat.codes.to_numpy()
    y_pred = pd.Series(y_pred).astype("category").cat.codes.to_numpy()

    n = len(y_true)
    if n == 0:
        return float("nan")

    _, true_counts = np.unique(y_true, return_counts=True)
    p_c = true_counts / n
    h_c = -np.sum(p_c * np.log(p_c + 1e-12))

    if h_c <= 1e-12:
        return 1.0

    pred_vals, pred_counts = np.unique(y_pred, return_counts=True)
    h_c_given_k = 0.0
    for k_val, nk in zip(pred_vals, pred_counts):
        idx = (y_pred == k_val)
        yk = y_true[idx]
        _, c_counts = np.unique(yk, return_counts=True)
        p_ck = c_counts / nk
        h_ck = -np.sum(p_ck * np.log(p_ck + 1e-12))
        h_c_given_k += (nk / n) * h_ck

    return max(0.0, 1.0 - h_c_given_k / h_c)


def compute_table_metrics(
        df_alert: pd.DataFrame,
        *,
        cluster_col: str,
        label_col: str,
        noise_label: int = -1,
        theta: float = 0.985,
        fixed_q: Optional[int] = None,
        q_agg: str = "mean_ceil",
        fp_label: Optional[int] = None,
        bad_fp_thr: float = 0.8,
        bad_contam_thr: float = 0.8,
        compute_hs_exclude_noise: bool = True,
        high_risk_label: Optional[int] = None
) -> Dict[str, Any]:
    """Compute standard clustering & workload reduction metrics"""
    if cluster_col not in df_alert.columns:
        raise ValueError(f"cluster_col '{cluster_col}' not found in dataframe")
    if label_col not in df_alert.columns:
        raise ValueError(f"label_col '{label_col}' not found in dataframe")

    d = df_alert[[cluster_col, label_col]].copy()
    d = d.dropna(subset=[cluster_col, label_col]).copy()
    d[cluster_col] = d[cluster_col].astype(int)

    try:
        d[label_col] = d[label_col].astype(int)
    except Exception:
        pass

    N = int(len(d))
    R = int((d[cluster_col] == noise_label).sum())
    C = N - R
    clustered = d[d[cluster_col] != noise_label]
    P = int(clustered[cluster_col].nunique()) if C > 0 else 0
    Q_base = 10

    coverage = (N - R) / N if N > 0 else float("nan")

    # Homogeneity
    hs_df = clustered if compute_hs_exclude_noise else d
    if len(hs_df) == 0 or hs_df[cluster_col].nunique() <= 1:
        hs = 1.0 if len(hs_df) > 0 else float("nan")
    else:
        hs = homogeneity_score_simple(hs_df[label_col].to_numpy(), hs_df[cluster_col].to_numpy())

    avg_cluster_size = (C / P) if P > 0 else float("nan")
    Q = math.ceil(Q_base * (1 / hs)) if hs > 0 else Q_base
    reviewed = (P * Q + R) if P > 0 else R
    wr = 1.0 - (reviewed / N) if N > 0 else float("nan")

    # Efficient cluster rate
    bad = 0
    if P > 0:
        for cid, g in clustered.groupby(cluster_col):
            m = int(len(g))
            if m <= 0:
                continue

            vc = g[label_col].value_counts(dropna=False)
            majority_frac = float(vc.iloc[0]) / m
            contamination_rate = 1.0 - majority_frac

            if fp_label is not None:
                all_fp_ratio = float((g[label_col] == fp_label).sum()) / m
            else:
                all_fp_ratio = 0.0

            if (all_fp_ratio > bad_fp_thr) or (contamination_rate > bad_contam_thr):
                bad += 1

        efficient_rate = 1.0 - (bad / P)
    else:
        efficient_rate = float("nan")

    return {
        "Alerts (N)": N,
        "Clusters (P)": P,
        "Noise/Unclustered (R)": R,
        "Coverage": coverage,
        "Homogeneity (HS)": hs,
        "Avg. cluster size": avg_cluster_size,
        "Sampling size (Q) @ θ": Q,
        "Reviewed alerts = P×Q + R": reviewed,
        "Workload Reduction (WR)": wr,
        "efficient-cluster rate": efficient_rate,
    }


# -----------------------------
# Main DeepCASE Pipeline
# -----------------------------
def run_deepcase(
    *,
    sample_frac: float = 1.0,
    max_rows: Optional[int] = None,
    seed: int = 42,
    input_path: Path,
    time_col: str,
    sheet_name: Optional[str],
    event_col: Optional[str],
    machine_col: Optional[str],
    label_col: str,

    # Sequencing
    context_length: int,
    timeout_s: float,

    # Model & clustering
    hidden_size: int,
    eps: float,
    min_samples: int,
    threshold: float,

    # Training
    epochs: int,
    batch_size: int,
    learning_rate: float,
    teach_ratio: float,

    # Interpreter
    iterations: int,
    query_batch_size: int,

    device: str,
    out_dir: Path,
    write_back_to_input: bool,

    # Metrics
    theta: float = 0.985,
    fixed_q: Optional[int] = None,
    q_agg: str = "mean_ceil",
    noise_label: int = -1,
    fp_label: Optional[int] = None,
    bad_fp_thr: float = 0.8,
    bad_contam_thr: float = 0.8,
    hs_include_noise: bool = False,
    high_risk_label: Optional[int] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_src = read_table(input_path, sheet_name=sheet_name)

    if label_col not in df_src.columns:
        raise ValueError(f"label_col='{label_col}' not found. Available columns: {list(df_src.columns)[:30]}...")

    df_dc, meta = build_deepcase_dataframe(
        df_src,
        time_col=time_col,
        event_col=event_col,
        machine_col=machine_col,
    )

    # Downsample if needed
    if sample_frac < 1.0:
        df_dc = df_dc.sample(frac=sample_frac, random_state=seed)
        df_dc = df_dc.sort_values("timestamp").reset_index(drop=True)

    if max_rows is not None and len(df_dc) > max_rows:
        df_dc = df_dc.sort_values("timestamp").head(max_rows).reset_index(drop=True)

    print(f"[DeepCASE] After sampling: rows={len(df_dc)}")

    # Sequence generation
    pre = Preprocessor(length=context_length, timeout=timeout_s)
    context, events, labels, mapping = pre.sequence(df_dc[["timestamp", "event", "machine"]], verbose=True)
    features = len(mapping)

    # Model initialization
    model = DeepCASE(
        features=features,
        max_length=context_length,
        hidden_size=hidden_size,
        eps=eps,
        min_samples=min_samples,
        threshold=threshold,
    ).to(device)

    context = context.to(device)
    events = events.to(device).reshape(-1, 1)

    # Train context builder
    model.context_builder.fit(
        X=context,
        y=events,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        teach_ratio=teach_ratio,
        verbose=True,
    )

    # Clustering
    clusters = model.interpreter.cluster(
        X=context,
        y=events,
        iterations=iterations,
        batch_size=query_batch_size,
        verbose=True,
    )

    # Save per-alert results
    df_out = df_dc.copy()
    df_out["deepcase_cluster"] = clusters.astype(int)

    df_src2 = df_src.reset_index(drop=False).rename(columns={"index": "row_index"})
    df_gt = df_src2[["row_index", label_col]].copy()
    df_out = df_out.merge(df_gt, on="row_index", how="left")
    df_out = df_out.rename(columns={label_col: "gt_label"})

    out_csv = out_dir / "deepcase_alert_clusters.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[DeepCASE] Saved: {out_csv}  rows={len(df_out)}")

    save_mapping_json(mapping, out_dir / "deepcase_event_mapping.json")
    with open(out_dir / "deepcase_run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Compute evaluation metrics
    metrics = compute_table_metrics(
        df_out,
        cluster_col="deepcase_cluster",
        label_col="gt_label",
        noise_label=noise_label,
        theta=theta,
        fixed_q=fixed_q,
        q_agg=q_agg,
        fp_label=fp_label,
        bad_fp_thr=bad_fp_thr,
        bad_contam_thr=bad_contam_thr,
        compute_hs_exclude_noise=not hs_include_noise,
        high_risk_label=high_risk_label,
    )
    df_metrics = pd.DataFrame([{"method": "DEEPCASE", **metrics}])
    metrics_csv = out_dir / "deepcase_metrics.csv"
    df_metrics.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    print("\n[DeepCASE] ===== Evaluation Metrics =====")
    print(df_metrics.to_string(index=False))
    print(f"[DeepCASE] Metrics saved: {metrics_csv}\n")

    # Optional: write cluster labels back to input file
    if write_back_to_input:
        df_src2 = df_src.reset_index(drop=False).rename(columns={"index": "row_index"})
        df_map = df_out[["row_index", "deepcase_cluster"]].drop_duplicates("row_index", keep="last")
        df_merged = df_src2.merge(df_map, on="row_index", how="left").drop(columns=["row_index"], errors="ignore")

        if str(input_path).lower().endswith(".csv"):
            df_merged.to_csv(input_path, index=False, encoding="utf-8-sig")
        else:
            df_merged.to_excel(input_path, index=False, sheet_name=(sheet_name or "Sheet1"))
        print(f"[DeepCASE] Cluster results written back to input file: {input_path}")


# -----------------------------
# Argument Parser
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser("run_deepcase_baseline")

    p.add_argument("--input", required=True, help="Path to input CSV/XLSX file")
    p.add_argument("--time-col", default="Timestamp", help="Time column name")
    p.add_argument("--sheet-name", default=None, help="Sheet name for XLSX files")

    p.add_argument("--event-col", default=None, help="Event column (auto-detected if not set)")
    p.add_argument("--machine-col", default=None, help="Machine/host column (auto-detected if not set)")
    p.add_argument("--label-col", default="Label", help="Ground-truth label column for evaluation")

    p.add_argument("--context-length", type=int, default=10)
    p.add_argument("--timeout-s", type=float, default=86400)

    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.2)

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--teach-ratio", type=float, default=0.5)

    p.add_argument("--device", default="auto", help="cpu / cuda / cuda:0 / auto")
    p.add_argument("--out-dir", default=".", help="Output directory")
    p.add_argument("--write-back", action="store_true", help="Write cluster labels back to input file")

    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--sample-frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--iterations", type=int, default=100, help="Interpreter optimization steps")
    p.add_argument("--query-batch-size", type=int, default=1024)

    # Metrics configuration
    p.add_argument("--theta", type=float, default=0.985, help="Target detection probability for Q@θ")
    p.add_argument("--fixed-q", type=int, default=None, help="Fixed sampling size (e.g., 10)")
    p.add_argument("--q-agg", default="mean_ceil", choices=["mean_ceil", "median", "p95"])
    p.add_argument("--noise-label", type=int, default=-1)
    p.add_argument("--fp-label", type=int, default=None, help="Label value representing false positive")
    p.add_argument("--bad-fp-thr", type=float, default=0.8)
    p.add_argument("--bad-contam-thr", type=float, default=0.8)
    p.add_argument("--hs-include-noise", action="store_true", help="Include noise in homogeneity score")
    p.add_argument("--high-risk-label", type=int, default=None, help="Label for high-risk alerts")

    return p.parse_args()


if __name__ == "__main__":
    # Get project root (parent of baseline/)
    project_root = Path(__file__).resolve().parent.parent

    # ========= Paths =========
    input_path = project_root / "data" / "sample_alerts.csv"
    out_dir = Path(".").resolve()

    # ========= Column Names =========
    time_col = "first_access_time"
    event_col = "signature_name"
    machine_col = None
    label_col = "label"

    sheet_name = None

    # ========= Sequencing =========
    context_length = 10
    timeout_s = 86400

    # ========= Model & Clustering =========
    hidden_size = 128
    eps = 0.1
    min_samples = 5
    threshold = 0.2

    # ========= Training =========
    epochs = 10
    batch_size = 256
    learning_rate = 1e-3
    teach_ratio = 0.5

    # ========= Inference =========
    iterations = 100
    query_batch_size = 512

    # ========= Device =========
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ========= Output =========
    write_back_to_input = False

    # ========= Metrics =========
    theta = 0.985
    fixed_q = 10
    q_agg = "mean_ceil"
    noise_label = -1
    fp_label = "False Positive"
    bad_fp_thr = 0.8
    bad_contam_thr = 0.8
    hs_include_noise = False
    high_risk_label = None

    max_rows = 100_000
    sample_frac = 1.0
    seed = 42

    run_deepcase(
        sample_frac=sample_frac,
        max_rows=max_rows,
        seed=seed,
        input_path=Path(input_path).resolve(),
        time_col=time_col,
        sheet_name=sheet_name,
        event_col=event_col,
        machine_col=machine_col,
        label_col=label_col,

        context_length=context_length,
        timeout_s=timeout_s,

        hidden_size=hidden_size,
        eps=eps,
        min_samples=min_samples,
        threshold=threshold,

        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        teach_ratio=teach_ratio,

        iterations=iterations,
        query_batch_size=query_batch_size,

        device=device,
        out_dir=out_dir,
        write_back_to_input=write_back_to_input,

        theta=theta,
        fixed_q=fixed_q,
        q_agg=q_agg,
        noise_label=noise_label,
        fp_label=fp_label,
        bad_fp_thr=bad_fp_thr,
        bad_contam_thr=bad_contam_thr,
        hs_include_noise=hs_include_noise,
        high_risk_label=high_risk_label,
    )