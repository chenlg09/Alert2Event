from __future__ import annotations

"""Segment-level embedding orchestrator.

This project already contains multiple embedders:

* ``HierarchicalSequenceEmbedder``: supports LSTM self-supervised sequence encoding.
* ``SegmentTextEmbedder``: embeds an entire segment by concatenating/chunking its alerts
  and running SBERT/Transformer (with a hashing fallback).

To keep ``__main__.py`` clean, this module provides a single entry point that selects
the embedding strategy via a config flag.

This file also adds:
  - clear stdout prints of which embedding mode/backend is being used
  - optional progress bars for encoding
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None

from .hierarchical_sequence_embedder import (
    HierarchicalSequenceEmbedder,
    HierarchicalSequenceEmbedderConfig,
    LSTMSelfSupConfig,
    l2_normalize_np,
)
from .segment_text_embedder import SegmentTextEmbedder, SegmentTextEmbedderConfig


@dataclass
class SegmentEmbedderConfig:
    """Config for segment embedding.

    mode:
      - "lstm_selfsup": train/use LSTM self-supervised encoder (sequence-aware)
      - "sbert_segment": do NOT use LSTM; embed the whole segment with SBERT/Transformer
                         (chunked concatenation + order-aware pooling)
    """

    mode: str = "lstm_selfsup"

    # shared
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_device: Optional[str] = None
    embed_batch_size: int = 128
    embed_max_length: int = 256
    max_alerts_per_segment: Optional[int] = None

    # cleaning (both modes)
    drop_placeholders: bool = True
    drop_long_numbers: bool = False
    long_number_len: int = 10
    drop_float_like: bool = True

    # logging
    verbose: bool = True
    progress: bool = True

    # LSTM-only
    lstm_device: str = "cpu"
    lstm_ckpt_path: Optional[str] = None
    train_if_no_ckpt: bool = True
    force_retrain: bool = False
    save_ckpt_after_train: bool = True
    lstm: LSTMSelfSupConfig = field(default_factory=LSTMSelfSupConfig)

    # SBERT-segment-only
    segment_text: SegmentTextEmbedderConfig = field(default_factory=SegmentTextEmbedderConfig)


class SegmentEmbedder:
    """High-level segment embedder.

    Usage:
      embedder = SegmentEmbedder(cfg)
      embedder.fit(train_segments_text_2d)   # only needed for LSTM mode
      X = embedder.encode_segments(segments_text_2d)
    """

    def __init__(self, cfg: SegmentEmbedderConfig):
        self.cfg = cfg
        self._mode = cfg.mode.strip().lower()

        if self._mode == "lstm_selfsup":
            hcfg = HierarchicalSequenceEmbedderConfig(
                model_name=cfg.model_name,
                device=cfg.embed_device,
                sequence_encoder="lstm_selfsup",
                drop_placeholders=cfg.drop_placeholders,
                drop_long_numbers=cfg.drop_long_numbers,
                long_number_len=cfg.long_number_len,
                drop_float_like=cfg.drop_float_like,
                embed_batch_size=cfg.embed_batch_size,
                embed_max_length=cfg.embed_max_length,
                max_alerts_per_segment=cfg.max_alerts_per_segment,
                lstm=cfg.lstm,
            )
            self._impl = HierarchicalSequenceEmbedder(hcfg)

        elif self._mode == "sbert_segment":
            # Copy, then override with shared params
            stcfg = cfg.segment_text
            stcfg.model_name = cfg.model_name
            stcfg.device = cfg.embed_device
            stcfg.drop_placeholders = cfg.drop_placeholders
            stcfg.drop_long_numbers = cfg.drop_long_numbers
            stcfg.long_number_len = cfg.long_number_len
            stcfg.batch_size = cfg.embed_batch_size
            stcfg.max_length = cfg.embed_max_length
            # logging
            stcfg.verbose = cfg.verbose
            stcfg.progress = cfg.progress
            self._impl = SegmentTextEmbedder(stcfg)

        else:
            raise ValueError(
                f"Unknown SegmentEmbedder mode: {cfg.mode}. "
                f"Use 'lstm_selfsup' or 'sbert_segment'."
            )

        if self.cfg.verbose:
            print(
                "[SegmentEmbedder] "
                f"mode={self._mode} model={self.cfg.model_name} device={self.cfg.embed_device} "
                f"batch={self.cfg.embed_batch_size} max_length={self.cfg.embed_max_length} "
                f"max_alerts_per_segment={self.cfg.max_alerts_per_segment} "
                f"clean(drop_placeholders={self.cfg.drop_placeholders}, drop_float_like={self.cfg.drop_float_like}, "
                f"drop_long_numbers={self.cfg.drop_long_numbers}, long_number_len={self.cfg.long_number_len}) "
                f"{self.backend_info()}"
            )

    @property
    def mode(self) -> str:
        return self._mode

    def backend_info(self) -> str:
        """Returns a short string describing the text embedding backend."""
        b = getattr(self._impl, "backend", None)
        if b is None:
            return "backend=unknown"
        mode = getattr(b, "mode", "unknown")
        dim = getattr(b, "dim", None)
        return f"backend={mode} dim={dim}"

    def fit(self, segments_text_2d: Sequence[Sequence[str]]) -> None:
        """Train/load the LSTM self-supervised encoder if in LSTM mode."""
        if self._mode != "lstm_selfsup":
            if self.cfg.verbose:
                print("[SegmentEmbedder] fit(): skip (mode is not lstm_selfsup)")
            return

        # Stats
        if self.cfg.verbose:
            lens = [len(s) for s in segments_text_2d]
            if lens:
                print(
                    "[SegmentEmbedder] fit(): "
                    f"n_segments={len(lens)} alerts_per_segment(min/mean/max)="
                    f"{min(lens)}/{sum(lens)/len(lens):.1f}/{max(lens)}"
                )

        ckpt_path = Path(self.cfg.lstm_ckpt_path) if self.cfg.lstm_ckpt_path else None

        if self.cfg.force_retrain:
            if self.cfg.verbose:
                print("[SegmentEmbedder] fit(): FORCE_RETRAIN -> training LSTM self-sup ...")
            self._impl.fit(segments_text_2d)
            if ckpt_path is not None and self.cfg.save_ckpt_after_train:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                self._impl.save_lstm(str(ckpt_path))
                if self.cfg.verbose:
                    print(f"[SegmentEmbedder] fit(): saved LSTM ckpt: {ckpt_path}")
            return

        # Not force retrain
        if ckpt_path is not None and ckpt_path.exists():
            self._impl.load_lstm(str(ckpt_path))
            if self.cfg.verbose:
                print(f"[SegmentEmbedder] fit(): loaded LSTM ckpt: {ckpt_path}")
            return

        if ckpt_path is not None and (not ckpt_path.exists()) and (not self.cfg.train_if_no_ckpt):
            raise FileNotFoundError(f"LSTM ckpt not found: {ckpt_path}")

        if not self.cfg.train_if_no_ckpt and ckpt_path is None:
            raise RuntimeError("No lstm_ckpt_path and train_if_no_ckpt=False")

        if self.cfg.verbose:
            print("[SegmentEmbedder] fit(): ckpt missing -> training LSTM self-sup ...")

        self._impl.fit(segments_text_2d)
        if ckpt_path is not None and self.cfg.save_ckpt_after_train:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            self._impl.save_lstm(str(ckpt_path))
            if self.cfg.verbose:
                print(f"[SegmentEmbedder] fit(): saved LSTM ckpt: {ckpt_path}")

    def encode_segments(self, segments_text_2d: Sequence[Sequence[str]]) -> np.ndarray:
        """Encode segments into a 2D numpy array (n_segments, dim)."""
        if self.cfg.verbose:
            lens = [len(s) for s in segments_text_2d]
            if lens:
                print(
                    "[SegmentEmbedder] encode_segments(): "
                    f"n_segments={len(lens)} alerts_per_segment(min/mean/max)="
                    f"{min(lens)}/{sum(lens)/len(lens):.1f}/{max(lens)}"
                )
            else:
                print("[SegmentEmbedder] encode_segments(): n_segments=0")

        # SegmentTextEmbedder already provides its own progress bar.
        if self._mode == "sbert_segment":
            X = self._impl.encode_segments(segments_text_2d).astype(np.float32)
            return l2_normalize_np(X)

        # LSTM mode: add a progress bar at segment level (encode_segment is per segment).
        it = enumerate(segments_text_2d)
        if self.cfg.progress and tqdm is not None:
            it = tqdm(it, total=len(segments_text_2d), desc="Embed segments (lstm_selfsup)")

        vecs = []
        for i, seg in it:
            v = self._impl.encode_segment(seg)
            vecs.append(v)
            if self.cfg.progress and tqdm is not None:
                try:
                    it.set_postfix({"alerts": len(seg)})
                except Exception:
                    pass

        X = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, 1), dtype=np.float32)
        return l2_normalize_np(X)
