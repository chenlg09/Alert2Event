from __future__ import annotations

"""SBERT/Transformer segment embedder (no LSTM).

This embedder turns each *segment* (a list of alert texts) into a single vector.

Pipeline:
  1) Clean each alert text.
  2) Build ordered chunks to avoid over-truncation.
  3) Embed chunks with a text embedding backend:
     - sentence-transformers
     - transformers (mean pooling)
     - hashing fallback
  4) Aggregate chunk embeddings with a light order signal:
     mean(chunk_emb + positional_encoding).

Verbose prints and progress bars can be enabled via config.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


_PLACEHOLDER_RE = re.compile(r"\b(-1(\.0+)?|nan|none|null)\b", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def clean_text(
    s: str,
    *,
    drop_placeholders: bool = True,
    drop_long_numbers: bool = False,
    long_number_len: int = 10,
) -> str:
    if s is None:
        return ""
    s = str(s)

    if drop_placeholders:
        s = _PLACEHOLDER_RE.sub(" ", s)

    if drop_long_numbers:
        s = re.sub(rf"\b\d{{{long_number_len},}}\b", " ", s)

    s = _SPACE_RE.sub(" ", s).strip()
    return s


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return X / n


def sinusoidal_positional_encoding(length: int, dim: int) -> np.ndarray:
    if length <= 0:
        return np.zeros((0, dim), dtype=np.float32)

    pe = np.zeros((length, dim), dtype=np.float32)
    position = np.arange(length, dtype=np.float32)[:, None]
    div_term = np.exp(np.arange(0, dim, 2, dtype=np.float32) * (-np.log(10000.0) / dim))

    pe[:, 0::2] = np.sin(position * div_term)
    if dim % 2 == 1:
        pe[:, 1::2] = np.cos(position * div_term)[:, : pe[:, 1::2].shape[1]]
    else:
        pe[:, 1::2] = np.cos(position * div_term)
    return pe


def _hash_char_ngrams(text: str, *, dim: int = 384, ngram_range: Tuple[int, int] = (3, 5)) -> np.ndarray:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return np.zeros((dim,), dtype=np.float32)

    v = np.zeros((dim,), dtype=np.float32)
    for n in range(ngram_range[0], ngram_range[1] + 1):
        if len(text) < n:
            continue
        for i in range(0, len(text) - n + 1):
            g = text[i : i + n]
            h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            hv = int.from_bytes(h, "little", signed=False)
            j = hv % dim
            sign = -1.0 if ((hv >> 1) & 1) else 1.0
            v[j] += sign

    v = v[None, :]
    v = l2_normalize(v)[0]
    return v.astype(np.float32)


class _TextEmbeddingBackend:
    """Text embedding backend:

    1) sentence-transformers
    2) transformers + torch (mean pooling)
    3) hashing fallback

    The goal is: always runnable.
    """

    def __init__(self, model_name: str, device: Optional[str] = None, hashing_dim: int = 384):
        self.model_name = model_name
        self.device = device
        self._mode: str
        self._st_model = None
        self._hf_tokenizer = None
        self._hf_model = None
        self._hashing_dim = hashing_dim
        self._torch = None
        self._cached_dim: Optional[int] = None

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(model_name, device=device)
            self._mode = "sentence_transformers"
            return
        except Exception:
            pass

        try:
            import torch  # type: ignore
            from transformers import AutoModel, AutoTokenizer  # type: ignore

            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._hf_model = AutoModel.from_pretrained(model_name)
            self._hf_model.eval()
            if device:
                self._hf_model.to(device)
            self._mode = "transformers"
            self._torch = torch
            return
        except Exception:
            self._mode = "hashing"
            return

    @property
    def mode(self) -> str:
        return str(self._mode)

    @property
    def dim(self) -> int:
        if self._cached_dim is not None:
            return int(self._cached_dim)

        if self._mode == "sentence_transformers":
            v = self.encode(["test"], normalize=True, show_progress_bar=False)
            self._cached_dim = int(v.shape[1])
            return int(self._cached_dim)

        if self._mode == "transformers":
            self._cached_dim = int(self._hf_model.config.hidden_size)  # type: ignore
            return int(self._cached_dim)

        if self._mode == "hashing":
            self._cached_dim = int(self._hashing_dim)
            return int(self._cached_dim)

        raise RuntimeError("Unknown backend mode")

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        normalize: bool = True,
        max_length: int = 512,
        show_progress_bar: bool = False,
        progress_desc: str = "SBERT encode",
    ) -> np.ndarray:
        texts = [t if t is not None else "" for t in texts]

        if self._mode == "sentence_transformers":
            emb = self._st_model.encode(  # type: ignore
                list(texts),
                batch_size=batch_size,
                show_progress_bar=bool(show_progress_bar),
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
            return emb.astype(np.float32)

        if self._mode == "transformers":
            torch = self._torch
            tok = self._hf_tokenizer  # type: ignore
            model = self._hf_model  # type: ignore

            outs = []
            it = range(0, len(texts), batch_size)
            if show_progress_bar and tqdm is not None:
                it = tqdm(it, desc=progress_desc, total=(len(texts) + batch_size - 1) // batch_size)

            with torch.no_grad():
                for i in it:
                    batch = texts[i : i + batch_size]
                    inputs = tok(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    if self.device:
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    out = model(**inputs)
                    last_hidden = out.last_hidden_state  # (B, T, H)
                    attn_mask = inputs["attention_mask"].unsqueeze(-1)  # (B, T, 1)

                    masked = last_hidden * attn_mask
                    sum_vec = masked.sum(dim=1)
                    denom = attn_mask.sum(dim=1).clamp(min=1)
                    emb = sum_vec / denom  # (B, H)

                    emb = emb.cpu().numpy().astype(np.float32)
                    outs.append(emb)

            emb = np.vstack(outs) if outs else np.zeros((0, self.dim), dtype=np.float32)
            if normalize and emb.shape[0] > 0:
                emb = l2_normalize(emb)
            return emb

        if self._mode == "hashing":
            it_texts = texts
            if show_progress_bar and tqdm is not None:
                it_texts = tqdm(list(texts), desc=progress_desc, total=len(texts))

            vecs = [_hash_char_ngrams(t, dim=self._hashing_dim) for t in it_texts]
            emb = np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)
            if normalize and emb.shape[0] > 0:
                emb = l2_normalize(emb)
            return emb

        raise RuntimeError("Unknown backend mode")


@dataclass
class SegmentTextEmbedderConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: Optional[str] = None

    # chunking
    alert_sep: str = "\n"
    drop_placeholders: bool = True
    drop_long_numbers: bool = False
    long_number_len: int = 10

    max_alerts_per_chunk: int = 64
    max_chars_per_chunk: int = 8000

    # backend
    batch_size: int = 16
    max_length: int = 512

    # logging
    verbose: bool = True
    progress: bool = True


class SegmentTextEmbedder:
    """Segment -> vector using SBERT/Transformer backend.

    Long segments are chunked first, then chunk embeddings are pooled.
    """

    def __init__(self, config: SegmentTextEmbedderConfig):
        self.cfg = config
        self.backend = _TextEmbeddingBackend(config.model_name, device=config.device)

        if self.cfg.verbose:
            print(
                "[SegmentTextEmbedder] "
                f"backend={self.backend.mode} dim={self.backend.dim} "
                f"device={self.cfg.device} batch={self.cfg.batch_size} max_length={self.cfg.max_length} "
                f"chunk(max_alerts={self.cfg.max_alerts_per_chunk}, max_chars={self.cfg.max_chars_per_chunk})"
            )

    def _segment_to_chunks(self, segment: Sequence[str]) -> List[str]:
        chunks: List[str] = []
        cur: List[str] = []
        cur_chars = 0

        for a in segment:
            a = clean_text(
                a,
                drop_placeholders=self.cfg.drop_placeholders,
                drop_long_numbers=self.cfg.drop_long_numbers,
                long_number_len=self.cfg.long_number_len,
            )
            if not a:
                continue

            add_len = len(a) + len(self.cfg.alert_sep)
            too_many_alerts = self.cfg.max_alerts_per_chunk > 0 and len(cur) >= self.cfg.max_alerts_per_chunk
            too_many_chars = self.cfg.max_chars_per_chunk > 0 and (cur_chars + add_len) > self.cfg.max_chars_per_chunk

            if cur and (too_many_alerts or too_many_chars):
                chunks.append(self.cfg.alert_sep.join(cur))
                cur = []
                cur_chars = 0

            cur.append(a)
            cur_chars += add_len

        if cur:
            chunks.append(self.cfg.alert_sep.join(cur))

        if not chunks:
            chunks = [""]
        return chunks

    def _encode_from_chunks(self, chunks: List[str]) -> np.ndarray:
        chunk_emb = self.backend.encode(
            chunks,
            batch_size=self.cfg.batch_size,
            normalize=True,
            max_length=self.cfg.max_length,
            show_progress_bar=False,
        )  # (C, D)

        if chunk_emb.shape[0] == 1:
            return chunk_emb[0].astype(np.float32)

        pe = sinusoidal_positional_encoding(chunk_emb.shape[0], chunk_emb.shape[1])
        v = (chunk_emb + pe).mean(axis=0, keepdims=True)
        v = l2_normalize(v)[0]
        return v.astype(np.float32)

    def encode_segment(self, segment: Sequence[str]) -> np.ndarray:
        chunks = self._segment_to_chunks(segment)
        return self._encode_from_chunks(chunks)

    def encode_segments(self, segments_2d: Sequence[Sequence[str]]) -> np.ndarray:
        n = len(segments_2d)
        if self.cfg.verbose:
            lens = [len(s) for s in segments_2d]
            if lens:
                print(
                    "[SegmentTextEmbedder] encoding segments: "
                    f"n_segments={n} alerts_per_segment(min/mean/max)="
                    f"{min(lens)}/{sum(lens)/len(lens):.1f}/{max(lens)}"
                )
            else:
                print("[SegmentTextEmbedder] encoding segments: n_segments=0")

        it = enumerate(segments_2d)
        if self.cfg.progress and tqdm is not None:
            it = tqdm(it, total=n, desc="Embed segments (sbert_segment)")

        vecs: List[np.ndarray] = []
        for i, seg in it:
            chunks = self._segment_to_chunks(seg)
            v = self._encode_from_chunks(chunks)
            vecs.append(v)

            if self.cfg.progress and tqdm is not None:
                try:
                    it.set_postfix({"alerts": len(seg), "chunks": len(chunks)})
                except Exception:
                    pass

        return np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, self.backend.dim), dtype=np.float32)


def _cosine_matrix(X: np.ndarray) -> np.ndarray:
    Xn = l2_normalize(X.copy())
    return np.clip(Xn @ Xn.T, -1.0, 1.0)


def main() -> None:
    # quick demo
    seg_a = [
        "GPL SNMP public access udp 2101411 140201.48 4 17 extip1 57239 intipX 161 0.9982 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140201.52 1 17 extip2 32050 intipY 161 0.9982 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140202.83 1 17 extip5 34702 intipZ 161 0.9982 -1 -1 -1",
    ]

    seg_b = [
        "GPL SNMP public access udp 2101411 140201.50 2 17 extip9 43439 intip7 161 0.9983 -1 -1 -1",
        "GPL SNMP public access udp 2101411 140203.08 30 17 extip11 49165 intip9 161 0.9983 -1 -1 -1",
        "ET DOS Possible SSDP Amplification Scan in Progress 2019102 152.92 2 17 extip7 -1 -1 1900 0.7032 -1",
    ]

    seg_c = [
        "ET EXPLOIT D-Link Devices HNAP Command Execution 2020899 841.20 1 6 extip4 44774 intip3 80 0.7257 -1",
        "ET WEB_SERVER WGET Command Specifying Output in HTTP Headers 2019309 841.31 1 6 extip4 44774 intip3 80 0.7257 -1",
        "ET WEB_SERVER Possible D-Link Router HNAP Protocol Security Bypass Attempt 2010698 757.12 1 6 extip4 44774 intip3 80 0.2992 -1",
    ]

    segments_2d = [seg_a, seg_b, seg_c]

    embedder = SegmentTextEmbedder(
        SegmentTextEmbedderConfig(
            model_name="/home/chw/model/all-MiniLM-L6-v2",
            device=None,
            drop_placeholders=True,
            verbose=True,
            progress=True,
        )
    )

    X = embedder.encode_segments(segments_2d)
    sims = _cosine_matrix(X)

    print(f"backend={embedder.backend.mode}  X.shape={X.shape}")
    print("row norms:", np.linalg.norm(X, axis=1))
    print("cosine similarity matrix:")
    print(np.round(sims, 4))

    seg_a_rev = list(reversed(seg_a))
    v1 = embedder.encode_segment(seg_a)
    v2 = embedder.encode_segment(seg_a_rev)
    s = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    print("cos(seg_a, reversed(seg_a)) =", round(s, 4))


if __name__ == "__main__":
    main()
