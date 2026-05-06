"""
Example: Run Alert2Event Pipeline
================================
This script demonstrates how to call the main pipeline using subprocess (CLI).

Usage:
    python example/run_pipeline.py
"""

import subprocess
import sys
from pathlib import Path


def run_pipeline(
    input_path: str = "data/parsed_alerts_dmz.csv",
    time_col: str = "ts",
    group_cols: str = "source_ip",
    output_dir: str = "outputs/example_run",
    embed_mode: str = "lstm_selfup",
    cluster_algo: str = "dbscan",
    dbscan_eps: float = 0.3,
    embed_device: str = "cuda:1",
    lstm_device: str = "cuda:1",
):
    """
    Run the full Alert2Event pipeline via CLI.

    Args:
        input_path: Path to input CSV file
        time_col: Name of the timestamp column
        group_cols: Column(s) to group alerts by (comma-separated)
        output_dir: Output directory for results
        embed_mode: Embedding mode - "sbert_segment" or "lstm_selfsup"
        cluster_algo: Clustering algorithm - "dbscan" or "hdbscan"
        dbscan_eps: DBSCAN epsilon parameter
        embed_device: Embedding device (e.g., "cuda:1")
        lstm_device: LSTM device (e.g., "cuda:1")
    """
    project_root = Path(__file__).resolve().parent.parent
    input_path = Path(input_path)
    if not input_path.is_absolute():
        input_path = project_root / input_path

    cmd = [
        sys.executable,
        str(project_root / "__main__.py"),
        "--input", str(input_path),
        "--time_col", time_col,
        "--group_cols", group_cols,
        "--output_dir", output_dir,
        "--embed_mode", embed_mode,
        "--cluster_algo", cluster_algo,
        "--dbscan_eps", str(dbscan_eps),
        "--embed_device", embed_device,
        "--lstm_device", lstm_device,
    ]

    print(f"[Pipeline] Running command:")
    print(f"    {' '.join(cmd)}")
    print("-" * 50)

    result = subprocess.run(cmd, cwd=str(project_root))
    return result.returncode


if __name__ == "__main__":
    # Example usage
    run_pipeline(
        input_path="data/sample_alerts.csv",
        time_col="first_access_time",
        group_cols="alarm_sip",
        output_dir="outputs/example_run",
        embed_mode="lstm_selfsup",
        cluster_algo="dbscan",
        dbscan_eps=0.3,
        embed_device="cuda:1",
        lstm_device="cuda:1",
    )
