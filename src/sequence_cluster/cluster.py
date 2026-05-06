# -*- coding: utf-8 -*-
"""
HDBSCAN cluster entry: segments_2d -> sequential vectors X -> HDBSCAN -> labels

Usage examples (in project root):
1) As a module (recommended):
   python -m alerts_embedding.hdbscan_cluster

2) As a script (also supported):
   python alerts_embedding/hdbscan_cluster.py

Direct call in your pipeline:
   labels, probs, outliers, X = cluster_segments_hdbscan(segments_2d, ...)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import hdbscan  # type: ignore
except Exception as e:
    hdbscan = None
    _HDBSCAN_IMPORT_ERR = e

# Support both script-run and module-run import styles
try:
    from alerts_embedding.hierarchical_sequence_embedder import (
        HierarchicalSequenceEmbedder,
        HierarchicalSequenceEmbedderConfig,
        LSTMSelfSupConfig,
        cosine_matrix,
    )
except Exception:
    from hierarchical_sequence_embedder import (  # type: ignore
        HierarchicalSequenceEmbedder,
        HierarchicalSequenceEmbedderConfig,
        LSTMSelfSupConfig,
        cosine_matrix,
    )


def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return X / n


def cluster_segments_hdbscan(
    segments_2d: Sequence[Sequence[str]],
    *,
    # embedding / lstm
    model_name: str = "/home/chw/model/all-MiniLM-L6-v2",
    embed_device: Optional[str] = None,
    lstm_device: str = "cpu",
    lstm_ckpt_path: Optional[str] = None,
    train_if_no_ckpt: bool = True,
    save_ckpt_after_train: bool = True,
    # Cleaning
    drop_placeholders: bool = True,
    drop_float_like: bool = True,
    drop_long_numbers: bool = False,
    long_number_len: int = 10,
    # embedding params
    embed_batch_size: int = 128,
    embed_max_length: int = 256,
    max_alerts_per_segment: Optional[int] = None,
    # lstm selfsup params
    lstm_hidden_size: int = 256,
    lstm_epochs: int = 10,
    lstm_batch_size: int = 256,
    lstm_steps_per_epoch: int = 2000,
    lstm_transitions_per_segment: int = 64,
    lstm_max_context_len: int = 32,
    lstm_lr: float = 1e-3,
    # hdbscan params
    min_cluster_size: int = 15,
    min_samples: Optional[int] = None,
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",  # "euclidean" (recommended) or "cosine_precomputed"
    core_dist_n_jobs: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      labels: (n,)  -1 for noise
      probabilities: (n,)  confidence that the point belongs to its cluster
      outlier_scores: (n,)  outlier score (higher = more outlier)
      X: (n, d)  segment vectors (L2 normalized)
    """
    if hdbscan is None:
        raise RuntimeError(
            f"hdbscan not installed or import failed: {_HDBSCAN_IMPORT_ERR}\n"
            f"Install: pip install hdbscan"
        )

    # Build embedder
    cfg = HierarchicalSequenceEmbedderConfig(
        model_name=model_name,
        device=embed_device,
        sequence_encoder="lstm_selfsup",
        drop_placeholders=drop_placeholders,
        drop_long_numbers=drop_long_numbers,
        long_number_len=long_number_len,
        drop_float_like=drop_float_like,
        embed_batch_size=embed_batch_size,
        embed_max_length=embed_max_length,
        max_alerts_per_segment=max_alerts_per_segment,
        lstm=LSTMSelfSupConfig(
            epochs=lstm_epochs,
            batch_size=lstm_batch_size,
            max_steps_per_epoch=lstm_steps_per_epoch,
            transitions_per_segment=lstm_transitions_per_segment,
            max_context_len=lstm_max_context_len,
            hidden_size=lstm_hidden_size,
            lr=lstm_lr,
            device=lstm_device,
        ),
    )

    emb = HierarchicalSequenceEmbedder(cfg)

    # Train/Load LSTM
    if lstm_ckpt_path:
        ckpt = Path(lstm_ckpt_path)
        if ckpt.exists():
            emb.load_lstm(str(ckpt))
        else:
            if not train_if_no_ckpt:
                raise FileNotFoundError(f"lstm_ckpt_path not found: {ckpt}")
            emb.fit(segments_2d)
            if save_ckpt_after_train:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                emb.save_lstm(str(ckpt))
    else:
        # No ckpt provided: train once
        if not train_if_no_ckpt:
            raise RuntimeError("lstm_ckpt_path not provided and train_if_no_ckpt=False")
        emb.fit(segments_2d)

    # Generate vectors
    X = emb.encode_segments(segments_2d).astype(np.float32)
    X = _l2_normalize(X)

    # HDBSCAN
    if metric == "cosine_precomputed":
        # Small data OK; large data will be O(n^2)
        D = 1.0 - cosine_matrix(X)
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="precomputed",
            cluster_selection_epsilon=cluster_selection_epsilon,
            core_dist_n_jobs=core_dist_n_jobs,
        )
        labels = clusterer.fit_predict(D)
    else:
        # Recommended: use euclidean for L2-normalized vectors
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_epsilon=cluster_selection_epsilon,
            core_dist_n_jobs=core_dist_n_jobs,
        )
        labels = clusterer.fit_predict(X)

    probabilities = getattr(clusterer, "probabilities_", None)
    outlier_scores = getattr(clusterer, "outlier_scores_", None)

    if probabilities is None:
        probabilities = np.zeros((len(labels),), dtype=np.float32)
    if outlier_scores is None:
        outlier_scores = np.zeros((len(labels),), dtype=np.float32)

    return labels.astype(np.int32), probabilities.astype(np.float32), outlier_scores.astype(np.float32), X


def summarize_clusters(
    segments_2d: Sequence[Sequence[str]],
    labels: np.ndarray,
    probabilities: Optional[np.ndarray] = None,
    outlier_scores: Optional[np.ndarray] = None,
    *,
    preview_alerts: int = 3,
) -> Dict[str, Any]:
    """
    Organize clustering results into a saveable/viewable structure.
    """
    n = len(labels)
    probs = probabilities if probabilities is not None else np.zeros((n,), dtype=np.float32)
    outs = outlier_scores if outlier_scores is not None else np.zeros((n,), dtype=np.float32)

    clusters: Dict[str, Any] = {}
    uniq = sorted(set(int(x) for x in labels.tolist()))
    for cid in uniq:
        idxs = np.where(labels == cid)[0].tolist()
        clusters[str(cid)] = {
            "size": len(idxs),
            "indices": idxs,
            "avg_probability": float(np.mean(probs[idxs])) if idxs else 0.0,
            "avg_outlier_score": float(np.mean(outs[idxs])) if idxs else 0.0,
            "examples": [
                {
                    "segment_index": int(i),
                    "probability": float(probs[i]),
                    "outlier_score": float(outs[i]),
                    "alerts_preview": list(segments_2d[i])[:preview_alerts],
                }
                for i in idxs[: min(10, len(idxs))]
            ],
        }

    result = {
        "n_segments": n,
        "n_noise": int(np.sum(labels == -1)),
        "n_clusters_excluding_noise": len([c for c in uniq if c != -1]),
        "clusters": clusters,
    }
    return result


def save_cluster_report(
    out_path: str | Path,
    report: Dict[str, Any],
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def main() -> None:
    # Demo data: 4 segments, where a and b are similar, c is different, a_rev is a reversed
    seg_a = [
        "GPL SNMP public access udp 2101411 140201.481767062 4 17 extip1 57239 intip1 161 0.998231361428064 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140201.525122158 1 17 extip2 32050 intip2 161 0.998249047813784 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140202.831533401 1 17 extip5 34702 intip3 161 0.998266557335646 -1 -1 -1",
        "ET DOS Possible SSDP Amplification Scan in Progress 2019102 152.92851488495 2 17 extip7 -1 -1 1900 0.703239878501459 -1",
        "GPL SNMP public access udp 2101411 140203.085553997 30 17 extip11 49165 intip4 161 0.998351513274127 -1 -1 -1",
    ]
    seg_a_rev = list(reversed(seg_a))

    seg_b = [
        "GPL SNMP public access udp 2101411 140203.058662406 1 17 extip13 19748 intip11 161 0.998367998141386 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140202.587507831 1 17 extip8 16114 intip6 161 0.998301052844666 -1 -1 -1",
        "ET VOIP Multiple Unauthorized SIP Responses UDP 2009700 169.331606460803 1 17 extip12 55688 intip10 5060 0.920225291213246 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140203.139337589 1 17 extip10 40685 intip8 161 0.998334861893058 -1 -1 -1",
    ]

    seg_c = [
        "ET EXPLOIT D-Link Devices Home Network Administration Protocol Command Execution 2020899 841.202278530143 1 6 extip4 44774 intip3 80 0.725752398713288 -1 -1 -1",
        "ET WEB_SERVER WGET Command Specifying Output in HTTP Headers 2019309 841.311867154235 1 6 extip4 44774 intip3 80 0.725752117278902 -1 -1 -1",
        "ET WEB_SERVER Possible D-Link Router HNAP Protocol Security Bypass Attempt 2010698 757.127525973285 1 6 extip4 44774 intip3 80 0.2992343261277 -1 -1 -1",
    ]

    segments_2d = [seg_a, seg_a_rev, seg_b, seg_c]

    # Demo data too small for HDBSCAN to produce stable clusters; here just to show it runs
    labels, probs, outs, X = cluster_segments_hdbscan(
        segments_2d,
        model_name="/home/chw/model/all-MiniLM-L6-v2",
        embed_device=None,
        lstm_device="cpu",
        lstm_ckpt_path=None,
        train_if_no_ckpt=True,
        drop_placeholders=True,
        drop_float_like=True,
        lstm_hidden_size=256,
        lstm_epochs=3,
        lstm_batch_size=64,
        lstm_steps_per_epoch=200,
        lstm_transitions_per_segment=16,
        lstm_max_context_len=8,
        # HDBSCAN: when data is small, reduce min_cluster_size
        min_cluster_size=2,
        min_samples=1,
        metric="euclidean",
        core_dist_n_jobs=1,
    )

    print("labels:", labels.tolist())
    print("probabilities:", np.round(probs, 4).tolist())
    print("outlier_scores:", np.round(outs, 4).tolist())

    rep = summarize_clusters(segments_2d, labels, probs, outs, preview_alerts=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
