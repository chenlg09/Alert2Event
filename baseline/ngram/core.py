from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def extract_ngram(sequence: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(sequence) < n:
        return []
    return [tuple(sequence[i : i + n]) for i in range(len(sequence) - n + 1)]


def _get_window_vector(ngrams_in_window: Sequence[Tuple[str, ...]], top_patterns: Sequence[Tuple[str, ...]]) -> np.ndarray:
    count = Counter(ngrams_in_window)
    vec = np.array([count.get(p, 0) for p in top_patterns], dtype=np.float32)
    s = float(vec.sum())
    return vec / s if s > 0 else vec


def ngram_event_segmentation(
    alert_seq: Sequence[str],
    n: int = 3,
    window_size: int = 6,
    threshold: float = 0.4,
    top_k: int = 20,
):
    """
    Sliding-window N-gram distribution drift segmentation.

    Returns:
      boundaries: List[int] - cut indices in [0, len(alert_seq)]
      window_vectors: List[np.ndarray] - normalized frequency vectors per window
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if len(alert_seq) < window_size:
        return [], []

    all_ngrams = extract_ngram(alert_seq, n)
    if not all_ngrams:
        return [], []

    top_patterns = [pat for pat, _ in Counter(all_ngrams).most_common(int(top_k))]

    window_vectors = []
    for i in range(len(alert_seq) - window_size + 1):
        win_grams = extract_ngram(alert_seq[i : i + window_size], n)
        window_vectors.append(_get_window_vector(win_grams, top_patterns))

    if len(window_vectors) < 2:
        return [], window_vectors

    boundaries: List[int] = []
    for i in range(len(window_vectors) - 1):
        sim = float(cosine_similarity([window_vectors[i]], [window_vectors[i + 1]])[0][0])
        if sim < float(threshold):
            boundaries.append(i + window_size)

    return boundaries, window_vectors

