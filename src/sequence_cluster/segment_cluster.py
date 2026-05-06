# -*- coding: utf-8 -*-
"""sequence_cluster.segment_clusterer

Provides a unified interface for segment vector clustering:
  - HDBSCAN
  - DBSCAN

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


try:
    import hdbscan  # type: ignore
except Exception:
    hdbscan = None

try:
    from sklearn.cluster import DBSCAN  # type: ignore
except Exception:
    DBSCAN = None


@dataclass
class SegmentClustererConfig:
    # "hdbscan" | "dbscan"
    algorithm: str = "hdbscan"

    # -----------------
    # HDBSCAN params
    # -----------------
    hdbscan_min_cluster_size: int = 10
    hdbscan_min_samples: Optional[int] = None
    hdbscan_metric: str = "euclidean"
    hdbscan_allow_single_cluster: bool = True
    hdbscan_core_dist_n_jobs: int = 8
    hdbscan_cluster_selection_epsilon: float = 0.0

    # -----------------
    # DBSCAN params
    # -----------------
    # For L2-normalized vectors, "cosine" is more intuitive (eps is cosine distance threshold)
    dbscan_eps: float = 0.3
    dbscan_min_samples: int = 5
    dbscan_metric: str = "cosine"


class SegmentClusterer:
    def __init__(self, cfg: SegmentClustererConfig):
        self.cfg = cfg

    def fit_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cluster segment vectors.

        Returns:
          labels: (n,)  -1 for noise
          probabilities: (n,)  HDBSCAN cluster confidence; DBSCAN returns all 0
          outlier_scores: (n,)  HDBSCAN outlier scores; DBSCAN returns all 0
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2D array, got shape={X.shape}")

        n = int(X.shape[0])
        algo = (self.cfg.algorithm or "").lower().strip()

        if algo == "hdbscan":
            if hdbscan is None:
                raise RuntimeError("hdbscan not installed. Install: pip install hdbscan")

            mcs = max(2, int(self.cfg.hdbscan_min_cluster_size))
            if mcs > n:
                mcs = max(2, n)

            ms = self.cfg.hdbscan_min_samples
            if ms is None:
                ms = max(1, mcs // 2)

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=int(ms),
                metric=str(self.cfg.hdbscan_metric),
                allow_single_cluster=bool(self.cfg.hdbscan_allow_single_cluster),
                core_dist_n_jobs=int(self.cfg.hdbscan_core_dist_n_jobs),
                cluster_selection_epsilon=float(self.cfg.hdbscan_cluster_selection_epsilon),
            )
            labels = clusterer.fit_predict(X).astype(np.int32)
            probs = getattr(clusterer, "probabilities_", None)
            outs = getattr(clusterer, "outlier_scores_", None)
            if probs is None:
                probs = np.zeros((n,), dtype=np.float32)
            if outs is None:
                outs = np.zeros((n,), dtype=np.float32)
            return labels, probs.astype(np.float32), outs.astype(np.float32)

        if algo == "dbscan":
            if DBSCAN is None:
                raise RuntimeError("scikit-learn not installed. Install: pip install scikit-learn")

            clusterer = DBSCAN(
                eps=float(self.cfg.dbscan_eps),
                min_samples=int(self.cfg.dbscan_min_samples),
                metric=str(self.cfg.dbscan_metric),
                n_jobs=-1,
            )
            labels = clusterer.fit_predict(X).astype(np.int32)
            # DBSCAN does not provide probability/outlier scores, return placeholders
            probs = np.zeros((n,), dtype=np.float32)
            outs = np.zeros((n,), dtype=np.float32)
            return labels, probs, outs

        raise ValueError(f"Unknown clustering algorithm: {self.cfg.algorithm}")
