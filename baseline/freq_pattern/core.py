from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def extract_freq_patterns(sequence: Sequence[str], max_len: int = 3, top_k: int = 20) -> List[Tuple[str, ...]]:
    if max_len < 2:
        raise ValueError("max_len must be >= 2")
    patterns: Counter[Tuple[str, ...]] = Counter()
    for l in range(2, int(max_len) + 1):
        if len(sequence) < l:
            continue
        for i in range(len(sequence) - l + 1):
            pat = tuple(sequence[i : i + l])
            patterns[pat] += 1
    return [p for p, _ in patterns.most_common(int(top_k))]


def _get_pattern_vector(seq_window: Sequence[str], patterns: Sequence[Tuple[str, ...]]) -> np.ndarray:
    count: Counter[Tuple[str, ...]] = Counter()
    for pat in patterns:
        l = len(pat)
        if len(seq_window) < l:
            continue
        for i in range(len(seq_window) - l + 1):
            if tuple(seq_window[i : i + l]) == pat:
                count[pat] += 1
    vec = np.array([count.get(p, 0) for p in patterns], dtype=np.float32)
    s = float(vec.sum())
    return vec / s if s > 0 else vec


def freq_pattern_event_segmentation(
    alert_seq: Sequence[str],
    window_size: int = 6,
    threshold: float = 0.4,
    top_k: int = 20,
    max_len: int = 3,
):
    """
    Sliding-window frequent-pattern distribution drift segmentation.

    Returns:
      boundaries: List[int]
      window_vectors: List[np.ndarray]
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if len(alert_seq) < window_size:
        return [], []

    patterns = extract_freq_patterns(alert_seq, max_len=int(max_len), top_k=int(top_k))
    window_vectors = []
    for i in range(len(alert_seq) - window_size + 1):
        win = alert_seq[i : i + window_size]
        window_vectors.append(_get_pattern_vector(win, patterns))

    if len(window_vectors) < 2:
        return [], window_vectors

    boundaries: List[int] = []
    for i in range(len(window_vectors) - 1):
        sim = float(cosine_similarity([window_vectors[i]], [window_vectors[i + 1]])[0][0])
        if sim < float(threshold):
            boundaries.append(i + window_size)

    return boundaries, window_vectors

