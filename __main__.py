# main_cli.py
from __future__ import annotations
import csv
import json
import sys
import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Optional

import numpy as np

# Import project modules
from src.sequence_cut.utils import (
    print_group_segments,
    summarize_segments
)


# =========================
# 1. CLI Argument Parsing
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description="Alert Sequence Clustering Pipeline (CLI Version)")

    # --- Basic I/O ---
    parser.add_argument("--input", "-i", type=str, required=True, help="Input file path (csv/xlsx)")
    parser.add_argument("--time_col", "-t", type=str, default="first_access_time",
                        help="Time column name (default: first_access_time)")
    parser.add_argument("--sheet_name", type=str, default=None, help="Excel sheet name (if xlsx)")
    parser.add_argument("--output_dir", "-o", type=str, default="outputs/manual_run",
                        help="Output directory (default: outputs/manual_run)")
    parser.add_argument("--group_cols", type=str, default="alarm_sip",
                        help="Grouping columns, comma-separated (default: alarm_sip)")

    # --- Feature Toggles ---
    parser.add_argument("--enable_llm", action="store_true", help="Enable LLM judgment step (default: False)")
    parser.add_argument("--save_plots", action="store_true", help="Save group segmentation plots")
    parser.add_argument("--auto_run_dir", action="store_true",
                        help="Auto-generate timestamped subdirectory in output_dir")

    # --- Segmentation Parameters ---
    parser.add_argument("--bin_size", type=str, default="auto", help="Bin size (default: auto)")
    parser.add_argument("--smooth_window", type=int, default=3, help="Smoothing window size (default: 3)")
    parser.add_argument("--valley_prominence", type=float, default=0.6,
                        help="Valley prominence threshold (default: 0.6)")
    parser.add_argument("--min_segment_len", type=int, default=5, help="Minimum segment length (default: 5)")
    parser.add_argument("--target_range", type=int, nargs=2, default=(10, 30), metavar=('MIN', 'MAX'),
                        help="Target segment length range (default: 10 30)")

    # --- Embedding & Clustering Parameters ---
    parser.add_argument("--embed_mode", type=str, default="lstm_selfsup", choices=["lstm_selfsup", "sbert_segment"],
                        help="Embedding mode (default: lstm_selfsup)")
    parser.add_argument("--cluster_algo", type=str, default="dbscan", choices=["hdbscan", "dbscan"],
                        help="Clustering algorithm (default: dbscan)")
    parser.add_argument("--dbscan_eps", type=float, default=0.3, help="DBSCAN eps (default: 0.3)")
    parser.add_argument("--hdbscan_min_cluster_size", type=int, default=10,
                        help="HDBSCAN min_cluster_size (default: 10)")

    # --- Model Paths ---
    parser.add_argument("--model_path", type=str, default="/home/chw/model/all-MiniLM-L6-v2", help="SBERT model path")
    parser.add_argument("--lstm_ckpt", type=str, default="models/lstm_selfsup.pt", help="LSTM checkpoint path")
    parser.add_argument("--lstm_device", type=str, default="cuda:0", help="LSTM device (default: cuda:0)")
    parser.add_argument("--embed_device", type=str, default="cuda:0", help="Embedding device (default: cuda:0)")

    return parser.parse_args()


# =========================
# 2. Main Execution Logic
# =========================
def main():
    args = parse_args()

    # Parse grouping columns
    GROUP_COLS = args.group_cols.split(",") if args.group_cols else None

    # Resolve output directory
    OUT_DIR = Path(args.output_dir).resolve()
    if args.auto_run_dir:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        OUT_DIR = OUT_DIR / f"run_{timestamp}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[CLI] Input File: {args.input}")
    print(f"[CLI] Output Dir: {OUT_DIR}")
    print(f"[CLI] Group Cols: {GROUP_COLS}")
    print(f"[CLI] LLM Judgment: {'Enabled' if args.enable_llm else 'Disabled'}")

    # --- Configuration Mapping ---
    # Map CLI args to internal variables to maintain compatibility with existing logic
    INPUT_PATH = args.input
    TIME_COL = args.time_col
    SHEET_NAME = args.sheet_name
    EMBED_MODEL_PATH = args.model_path
    LSTM_CKPT_PATH = args.lstm_ckpt
    SAVE_GROUP_PLOTS = args.save_plots
    EMBED_MODE = args.embed_mode
    CLUSTER_ALGO = args.cluster_algo
    DBSCAN_EPS = args.dbscan_eps
    HDBSCAN_MIN_CLUSTER_SIZE = args.hdbscan_min_cluster_size

    # Default parameters (preserved from original logic)
    GROUP_DROPNA = False
    EXCLUDE_GROUP_COLS_FROM_TEXT = True
    BIN_SIZE = args.bin_size
    SMOOTH_WINDOW = args.smooth_window
    VALLEY_PROMINENCE = args.valley_prominence
    SAVE_SEGMENT_SUMMARY = True
    GROUP_PLOT_MAX = 200
    SEGMENT_SUMMARY_CSV_NAME = "alert_group_segment_summary.csv"
    PRINT_GROUP_SEGMENTS = True
    PRINT_GROUP_FIRST_N = 5
    PRINT_MAX_SEGMENTS_PER_GROUP = 20
    LSTM_DEVICE = args.lstm_device
    LSTM_HIDDEN_SIZE = 256
    LSTM_EPOCHS = 10
    LSTM_BATCH_SIZE = 256
    LSTM_STEPS_PER_EPOCH = 4000
    LSTM_TRANSITIONS_PER_SEGMENT = 64
    LSTM_MAX_CONTEXT_LEN = 32
    LSTM_LR = 1e-3
    TRAIN_LSTM_IF_NO_CKPT = True
    FORCE_RETRAIN_LSTM = True
    SAVE_LSTM_CKPT = True
    EMBED_DEVICE = args.embed_device
    EMBED_BATCH_SIZE = 128
    EMBED_MAX_LENGTH = 256
    EMBED_VERBOSE = True
    EMBED_PROGRESS = True
    SEG_TEXT_ALERT_SEP = "\n"
    SEG_TEXT_MAX_ALERTS_PER_CHUNK = 64
    SEG_TEXT_MAX_CHARS_PER_CHUNK = 8000
    HDBSCAN_MIN_SAMPLES = None
    HDBSCAN_ALLOW_SINGLE_CLUSTER = True
    HDBSCAN_CORE_DIST_N_JOBS = 8
    HDBSCAN_CLUSTER_SELECTION_EPS = 0.0
    DBSCAN_MIN_SAMPLES = 5
    DBSCAN_METRIC = "cosine"
    SAVE_EMBEDDINGS = True
    SAVE_ALERT_LABELS = True
    KEEP_ROW_INDEX = True
    ROW_JOINER = "\t"
    ALERT_LABELS_CSV_NAME = "alerts_with_cluster_labels.csv"

    # =========================
    # 3. Pipeline Execution
    # =========================

    # 0) Setup paths and load data
    project_root = Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.preprocessing.preprocessing import preprocess_alerts, read_any_file
    from src.sequence_cut.sequence_cut import segment_by_density_findpeaks
    from src.alerts_embedding.segment_embedder import SegmentEmbedder, SegmentEmbedderConfig
    from src.alerts_embedding.hierarchical_sequence_embedder import LSTMSelfSupConfig
    from src.alerts_embedding.segment_text_embedder import SegmentTextEmbedderConfig
    from src.sequence_cluster.segment_cluster import SegmentClusterer, SegmentClustererConfig
    from tools.outputs_writer import build_per_alert_table, write_alert_label_outputs

    input_path = Path(INPUT_PATH)
    if not input_path.is_absolute():
        input_path = (project_root / input_path).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"[Main] Project Root: {project_root}")
    print(f"[Main] Input Path : {input_path}")

    df_source = read_any_file(str(input_path), sheet_name=SHEET_NAME)

    # Save runtime configuration
    run_cfg = {
        'input_path': str(input_path),
        'time_col': TIME_COL,
        'sheet_name': SHEET_NAME,
        'grouping': {'group_cols': GROUP_COLS},
        'segmentation': {'bin_size': BIN_SIZE, 'smooth_window': SMOOTH_WINDOW, 'valley_prominence': VALLEY_PROMINENCE},
        'embedding': {'mode': EMBED_MODE, 'model_name': EMBED_MODEL_PATH},
        'clustering': {'algo': CLUSTER_ALGO, 'dbscan_eps': DBSCAN_EPS},
        'llm_enabled': args.enable_llm
    }
    with open(OUT_DIR / 'run_config.json', 'w', encoding='utf-8') as f:
        json.dump(run_cfg, f, ensure_ascii=False, indent=2)

    # 1) Preprocessing
    groups, pp_meta = preprocess_alerts(
        file_path=str(input_path),
        time_col=TIME_COL,
        sheet_name=SHEET_NAME,
        drop_invalid_time=True,
        keep_row_index=KEEP_ROW_INDEX,
        joiner=ROW_JOINER,
        group_cols=GROUP_COLS,
        group_dropna=GROUP_DROPNA,
        exclude_group_cols_from_text=EXCLUDE_GROUP_COLS_FROM_TEXT,
    )

    total_alerts = int(sum(len(g["alert_list"]) for g in groups))
    print(f"[Preprocess] Groups={pp_meta.get('n_groups')} Alerts={total_alerts}")
    if total_alerts == 0:
        return

    # 2) Segmentation
    segments_2d: List[List[Any]] = []
    sorted_ts_all: List[Any] = []
    seg_group_keys: List[Any] = []
    seg_group_local_idx: List[int] = []

    seg_summary_path = OUT_DIR / SEGMENT_SUMMARY_CSV_NAME
    seg_summary_fp = None
    seg_writer = None

    if SAVE_SEGMENT_SUMMARY:
        summary_fields = ["group_key", "segment_in_group", "segment_len", "t_start", "t_end", "n_segments_in_group",
                          "n_alerts_in_group"]
        seg_summary_fp = open(seg_summary_path, "w", newline="", encoding="utf-8")
        seg_writer = csv.DictWriter(seg_summary_fp, fieldnames=summary_fields)
        seg_writer.writeheader()

    for gi, g in enumerate(groups):
        alert_list = g["alert_list"]
        time_list = g["time_list"]
        gkey = g.get("group_key")

        if len(alert_list) == 0:
            continue

        segments_g, debug_g = segment_by_density_findpeaks(
            alert_list, time_list,
            smooth_window=SMOOTH_WINDOW,
            valley_prominence=VALLEY_PROMINENCE,
        )

        if SAVE_GROUP_PLOTS and gi < (GROUP_PLOT_MAX or 99999):
            # Placeholder for plotting logic
            pass

        if PRINT_GROUP_SEGMENTS and gi < PRINT_GROUP_FIRST_N:
            print_group_segments(gkey, segments_g, debug_g, max_segments=PRINT_MAX_SEGMENTS_PER_GROUP)

        if seg_writer:
            rows = summarize_segments(segments_g, debug_g.get("sorted_ts"), group_key=gkey, include_time=True)
            for r in rows:
                seg_writer.writerow({
                    "group_key": r.get("group_key"),
                    "segment_in_group": r.get("segment_in_group"),
                    "segment_len": r.get("segment_len"),
                    "t_start": r.get("t_start"),
                    "t_end": r.get("t_end"),
                    "n_segments_in_group": len(segments_g),
                    "n_alerts_in_group": debug_g.get("n_alerts")
                })

        segments_2d.extend(segments_g)
        sorted_ts_all.extend(list(debug_g.get("sorted_ts", [])) if debug_g.get("sorted_ts") is not None else [""] * sum(
            len(s) for s in segments_g))

        for j in range(len(segments_g)):
            seg_group_keys.append(gkey)
            seg_group_local_idx.append(int(j))

    if seg_summary_fp:
        seg_summary_fp.close()

    debug = {"sorted_ts": sorted_ts_all}
    seg_sizes = np.array([len(s) for s in segments_2d], dtype=np.int32)

    print(f"[Segment] Total Segments: {len(segments_2d)}")
    if seg_sizes.size > 0:
        print(f"[Segment] Length Stats: min={int(seg_sizes.min())} max={int(seg_sizes.max())}")

    # 3) Embedding
    def alert_to_value_text(alert):
        if alert is None: return ""
        if isinstance(alert, dict): return " ".join([str(v) for v in alert.values() if v is not None])
        return str(alert).strip()

    def _strip_row_prefix(s):
        if not KEEP_ROW_INDEX: return alert_to_value_text(s)
        if s is None: return ""
        ss = str(s)
        parts = ss.split(ROW_JOINER, 1)
        return parts[1].replace(ROW_JOINER, " ").strip() if len(parts) == 2 else ss.strip()

    def segments_to_text_2d(segments_2d):
        return [[_strip_row_prefix(a) for a in seg] for seg in segments_2d]

    segments_text_2d = segments_to_text_2d(segments_2d)

    ckpt_path = (project_root / LSTM_CKPT_PATH).resolve()

    lstm_cfg = LSTMSelfSupConfig(
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        max_steps_per_epoch=LSTM_STEPS_PER_EPOCH,
        transitions_per_segment=LSTM_TRANSITIONS_PER_SEGMENT,
        max_context_len=LSTM_MAX_CONTEXT_LEN,
        hidden_size=LSTM_HIDDEN_SIZE,
        lr=LSTM_LR,
        device=LSTM_DEVICE,
    )

    seg_text_cfg = SegmentTextEmbedderConfig(
        model_name=EMBED_MODEL_PATH,
        device=EMBED_DEVICE,
        alert_sep=SEG_TEXT_ALERT_SEP,
        max_alerts_per_chunk=SEG_TEXT_MAX_ALERTS_PER_CHUNK,
        max_chars_per_chunk=SEG_TEXT_MAX_CHARS_PER_CHUNK,
        batch_size=EMBED_BATCH_SIZE,
        max_length=EMBED_MAX_LENGTH,
    )

    seg_embedder = SegmentEmbedder(
        SegmentEmbedderConfig(
            mode=EMBED_MODE,
            model_name=EMBED_MODEL_PATH,
            embed_device=EMBED_DEVICE,
            embed_batch_size=EMBED_BATCH_SIZE,
            embed_max_length=EMBED_MAX_LENGTH,
            lstm_ckpt_path=str(ckpt_path),
            train_if_no_ckpt=TRAIN_LSTM_IF_NO_CKPT,
            force_retrain=FORCE_RETRAIN_LSTM,
            save_ckpt_after_train=SAVE_LSTM_CKPT,
            lstm=lstm_cfg,
            segment_text=seg_text_cfg,
            verbose=EMBED_VERBOSE,
            progress=EMBED_PROGRESS,
        )
    )

    print(f"[Embed] Mode: {seg_embedder.mode}")
    seg_embedder.fit(segments_text_2d)
    X = seg_embedder.encode_segments(segments_text_2d).astype(np.float32)
    print(f"[Embed] Embedding Shape: {X.shape}")

    # 4) Clustering
    cluster_cfg = SegmentClustererConfig(
        algorithm=CLUSTER_ALGO,
        hdbscan_min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        hdbscan_min_samples=HDBSCAN_MIN_SAMPLES,
        hdbscan_metric="euclidean",
        hdbscan_allow_single_cluster=HDBSCAN_ALLOW_SINGLE_CLUSTER,
        hdbscan_core_dist_n_jobs=HDBSCAN_CORE_DIST_N_JOBS,
        hdbscan_cluster_selection_epsilon=HDBSCAN_CLUSTER_SELECTION_EPS,
        dbscan_eps=DBSCAN_EPS,
        dbscan_min_samples=DBSCAN_MIN_SAMPLES,
        dbscan_metric=DBSCAN_METRIC,
    )

    labels, probs, outs = SegmentClusterer(cluster_cfg).fit_predict(X)
    uniq, counts = np.unique(labels, return_counts=True)
    print("[Cluster] Label Distribution:", dict(zip([int(u) for u in uniq], [int(c) for c in counts])))

    # 5) Save Outputs
    if SAVE_EMBEDDINGS:
        np.save(OUT_DIR / "segment_embeddings.npy", X)
        np.save(OUT_DIR / "segment_labels.npy", labels)

    def build_cluster_report(segments_text_2d, labels, probabilities, outlier_scores, preview_alerts=3):
        n = int(labels.shape[0])
        probs = probabilities if probabilities is not None else np.zeros((n,))
        outs = outlier_scores if outlier_scores is not None else np.zeros((n,))
        uniq = sorted(set(int(x) for x in labels.tolist()))
        clusters = {}
        for cid in uniq:
            idxs = np.where(labels == cid)[0].tolist()
            clusters[str(cid)] = {
                "size": len(idxs),
                "indices": idxs,
                "avg_probability": float(np.mean(probs[idxs])) if idxs else 0.0,
                "examples": [{"segment_index": int(i), "alerts_preview": list(segments_text_2d[i])[:preview_alerts]} for
                             i in idxs[:20]]
            }
        return {"n_segments": n, "n_clusters": len([c for c in uniq if c != -1]), "clusters": clusters}

    report = build_cluster_report(segments_text_2d, labels, probs, outs)
    with open(OUT_DIR / "cluster_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if SAVE_ALERT_LABELS and KEEP_ROW_INDEX:
        df_alerts = build_per_alert_table(
            segments_2d=segments_2d,
            labels=labels,
            probabilities=probs,
            outlier_scores=outs,
            sorted_timestamps=debug.get('sorted_ts'),
            joiner=ROW_JOINER,
        )

        seg_sizes_list = [len(s) for s in segments_2d]
        if len(seg_group_keys) == len(seg_sizes_list):
            df_alerts["group_key"] = np.repeat(np.array(seg_group_keys, dtype=object), seg_sizes_list)
            df_alerts["group_local_segment_index"] = np.repeat(np.array(seg_group_local_idx, dtype=np.int32),
                                                               seg_sizes_list)

        write_alert_label_outputs(
            run_dir=OUT_DIR,
            df_source=df_source,
            time_col=TIME_COL,
            df_alerts=df_alerts,
        )
        print(f"[Output] Alert labels saved to {OUT_DIR}")

    # =========================
    # 6. LLM Judgment (Optional)
    # =========================
    if args.enable_llm:
        print("[LLM] Starting LLM Judgment...")
        try:
            from src.LLM_judgment import run_alert_judge
            final_csv = OUT_DIR / "final_result_with_judge.csv"
            run_alert_judge(
                input_csv=OUT_DIR / ALERT_LABELS_CSV_NAME,
                output_csv=final_csv,
            )
            print(f"[LLM] Judgment complete. Results saved to: {final_csv}")
        except ImportError:
            print("[Warning] LLM module not found (src.LLM_judgment). Skipping judgment step.")
        except Exception as e:
            print(f"[Error] LLM Judgment failed: {e}")

    print("[Main] Pipeline execution finished.")


# =========================
# 7. Entry Point
# =========================
if __name__ == "__main__":
    main()