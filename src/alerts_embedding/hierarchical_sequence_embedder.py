from __future__ import annotations

import re
import math
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x


# =========================
# General cleaning (field-agnostic)
# =========================
_PLACEHOLDER_RE = re.compile(r"\b(-1(\.0+)?|nan|none|null)\b", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def clean_text(
    s: str,
    *,
    drop_placeholders: bool = True,
    drop_long_numbers: bool = False,
    long_number_len: int = 10,
    drop_float_like: bool = True,
) -> str:
    """
    - drop_placeholders: remove -1/-1.0/nan/none/null
    - drop_long_numbers: remove long pure numbers (timestamps/random IDs)
    - drop_float_like : remove long decimals (>=6 digits), reduce false similarity from "template" numbers
    """
    if s is None:
        return ""
    s = str(s)

    if drop_placeholders:
        s = _PLACEHOLDER_RE.sub(" ", s)

    if drop_float_like:
        s = re.sub(r"\b\d+\.\d{6,}\b", " ", s)

    if drop_long_numbers:
        s = re.sub(rf"\b\d{{{long_number_len},}}\b", " ", s)

    s = _SPACE_RE.sub(" ", s).strip()
    return s


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n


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


# =========================
# Text embedding backend
# =========================
def _hash_char_ngrams(text: str, *, dim: int = 384, ngram_range=(3, 5)) -> np.ndarray:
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

    v = l2_normalize_np(v[None, :])[0]
    return v.astype(np.float32)


class TextEmbeddingBackend:
    """
    1) sentence-transformers
    2) transformers + torch (mean pooling)
    3) hashing fallback (ensures runnable)
    """

    def __init__(self, model_name: str, device: Optional[str] = None, hashing_dim: int = 384):
        self.model_name = model_name
        self.device = device
        self._hashing_dim = hashing_dim
        self._mode = None
        self._st_model = None
        self._hf_tokenizer = None
        self._hf_model = None

        # sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(model_name, device=device)
            self._mode = "sentence_transformers"
            return
        except Exception:
            pass

        # transformers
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
        if self._mode == "sentence_transformers":
            v = self.encode(["test"], normalize=True)
            return int(v.shape[1])
        if self._mode == "transformers":
            return int(self._hf_model.config.hidden_size)  # type: ignore
        if self._mode == "hashing":
            return int(self._hashing_dim)
        raise RuntimeError("Unknown backend mode")

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        normalize: bool = True,
        max_length: int = 256,
    ) -> np.ndarray:
        texts = [t if t is not None else "" for t in texts]

        if self._mode == "sentence_transformers":
            emb = self._st_model.encode(  # type: ignore
                list(texts),
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
            return emb.astype(np.float32)

        if self._mode == "transformers":
            torch = self._torch
            tok = self._hf_tokenizer  # type: ignore
            model = self._hf_model  # type: ignore

            outs = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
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
                emb = l2_normalize_np(emb)
            return emb

        if self._mode == "hashing":
            vecs = [_hash_char_ngrams(t, dim=self._hashing_dim) for t in texts]
            emb = np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)
            if normalize and emb.shape[0] > 0:
                emb = l2_normalize_np(emb)
            return emb

        raise RuntimeError("Unknown backend mode")


# =========================
# LSTM self-supervised training (InfoNCE)
# =========================
@dataclass
class LSTMSelfSupConfig:
    # Training sampling
    max_steps_per_epoch: int = 400
    batch_size: int = 128
    max_context_len: int = 16
    transitions_per_segment: int = 32
    min_segment_len: int = 2

    # Model
    hidden_size: int = 256
    num_layers: int = 1
    dropout: float = 0.1
    repr_mode: str = "delta"  # "last" or "delta"

    # Optimization
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    grad_clip: float = 1.0

    # Training device
    device: str = "cuda"


@dataclass
class HierarchicalSequenceEmbedderConfig:
    # Text embedding
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: Optional[str] = None  # Text embedding device: None/"cpu"/"cuda"

    # Cleaning
    drop_placeholders: bool = True
    drop_long_numbers: bool = False
    long_number_len: int = 10
    drop_float_like: bool = True

    # Single alert embedding
    embed_batch_size: int = 64
    embed_max_length: int = 256

    # Sequence encoder: positional_mean / transformer / lstm_selfsup
    sequence_encoder: str = "lstm_selfsup"

    # Truncate very long segments
    max_alerts_per_segment: Optional[int] = None

    # positional_mean
    positional_pe: bool = True

    # Transformer (random init, suitable for training/loading weights)
    transformer_heads: int = 4
    transformer_layers: int = 2
    transformer_dropout: float = 0.1
    transformer_use_cls: bool = True

    # LSTM self-supervised
    lstm: LSTMSelfSupConfig = field(default_factory=LSTMSelfSupConfig)


class HierarchicalSequenceEmbedder:
    """
    Input: segments_2d = List[List[str]] (each alert is a string)
    Output: one vector per segment (L2 normalized, can use cosine for clustering)

    - positional_mean: E + PE then mean
    - transformer    : lightweight TransformerEncoder (random init, limited when not trained)
    - lstm_selfsup   : LSTM with unsupervised training (next-step InfoNCE), generates sequence vectors after training
    """

    def __init__(self, config: HierarchicalSequenceEmbedderConfig):
        self.cfg = config
        self.backend = TextEmbeddingBackend(config.model_name, device=config.device)

        self._torch_ready = False
        self._transformer = None
        self._transformer_cls = None

        self._lstm_ready = False
        self._lstm_model = None
        self._lstm_pred = None

        if self.cfg.sequence_encoder.lower() == "transformer":
            self._init_transformer()
        if self.cfg.sequence_encoder.lower() == "lstm_selfsup":
            self._init_lstm()

    # -------------------------
    # Public API
    # -------------------------
    def encode_segments(self, segments_2d: Sequence[Sequence[str]]) -> np.ndarray:
        vecs = [self.encode_segment(seg) for seg in segments_2d]
        return np.vstack(vecs).astype(np.float32)

    def encode_segment(self, segment: Sequence[str]) -> np.ndarray:
        seg = list(segment)
        if self.cfg.max_alerts_per_segment is not None and len(seg) > self.cfg.max_alerts_per_segment:
            seg = seg[: self.cfg.max_alerts_per_segment]

        texts = [
            clean_text(
                s,
                drop_placeholders=self.cfg.drop_placeholders,
                drop_long_numbers=self.cfg.drop_long_numbers,
                long_number_len=self.cfg.long_number_len,
                drop_float_like=self.cfg.drop_float_like,
            )
            for s in seg
        ]
        texts = [t for t in texts if t]
        if not texts:
            return np.zeros((self.backend.dim,), dtype=np.float32)

        E = self.backend.encode(
            texts,
            batch_size=self.cfg.embed_batch_size,
            normalize=True,
            max_length=self.cfg.embed_max_length,
        )  # (m, d) L2 normalized

        mode = self.cfg.sequence_encoder.lower()
        if mode == "positional_mean":
            if self.cfg.positional_pe:
                pe = sinusoidal_positional_encoding(E.shape[0], E.shape[1])
                v = (E + pe).mean(axis=0, keepdims=True)
            else:
                v = E.mean(axis=0, keepdims=True)
            v = l2_normalize_np(v)[0]
            return v.astype(np.float32)

        if mode == "transformer":
            return self._encode_with_transformer(E)

        if mode == "lstm_selfsup":
            return self._encode_with_lstm(E)

        raise ValueError(f"Unknown sequence_encoder: {self.cfg.sequence_encoder}")

    # -------------------------
    # Transformer (optional)
    # -------------------------
    def _init_transformer(self) -> None:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        dim = self.backend.dim
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=self.cfg.transformer_heads,
            dim_feedforward=dim * 4,
            dropout=self.cfg.transformer_dropout,
            batch_first=True,
        )
        self._transformer = nn.TransformerEncoder(layer, num_layers=self.cfg.transformer_layers)

        if self.cfg.transformer_use_cls:
            self._transformer_cls = nn.Parameter(torch.zeros(1, 1, dim))

        self._transformer.eval()
        if self.cfg.device:
            self._transformer.to(self.cfg.device)
            if self._transformer_cls is not None:
                self._transformer_cls = nn.Parameter(self._transformer_cls.to(self.cfg.device))

        self._torch = torch
        self._torch_ready = True

    def _encode_with_transformer(self, E: np.ndarray) -> np.ndarray:
        if not self._torch_ready or self._transformer is None:
            self._init_transformer()

        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(E).unsqueeze(0)  # (1, m, d)
            if self.cfg.device:
                x = x.to(self.cfg.device)

            if self.cfg.transformer_use_cls:
                cls = self._transformer_cls
                x = torch.cat([cls.expand(x.size(0), -1, -1), x], dim=1)  # (1, m+1, d)
                out = self._transformer(x)  # (1, m+1, d)
                v = out[:, 0, :]
            else:
                out = self._transformer(x)
                v = out.mean(dim=1)

            v = v.detach().cpu().numpy().astype(np.float32)
            v = l2_normalize_np(v)[0]
            return v

    # -------------------------
    # LSTM self-supervised (InfoNCE)
    # -------------------------
    def _init_lstm(self) -> None:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        d = self.backend.dim
        h = self.cfg.lstm.hidden_size

        self._lstm_model = nn.LSTM(
            input_size=d,
            hidden_size=h,
            num_layers=self.cfg.lstm.num_layers,
            dropout=(self.cfg.lstm.dropout if self.cfg.lstm.num_layers > 1 else 0.0),
            batch_first=True,
        )
        self._lstm_pred = nn.Linear(h, d, bias=False)

        self._torch = torch
        self._lstm_ready = True

        dev = self.cfg.lstm.device
        self._lstm_model.to(dev)
        self._lstm_pred.to(dev)

    def fit(self, segments_2d: Sequence[Sequence[str]]) -> None:
        """
        Unsupervised LSTM training (next-step InfoNCE).
        """
        if self.cfg.sequence_encoder.lower() != "lstm_selfsup":
            raise RuntimeError("fit() only works when sequence_encoder='lstm_selfsup'.")

        if not self._lstm_ready:
            self._init_lstm()

        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        print("[Build] embedding sequences ...")
        emb_seqs = self._build_embedding_sequences(segments_2d)
        if not emb_seqs:
            raise RuntimeError("No valid embedding sequences. Check segments_2d and min_segment_len.")

        print("[Build] transition samples ...")
        samples = self._build_transition_samples(emb_seqs)
        if not samples:
            raise RuntimeError("No valid training samples (segments too short?).")

        model = self._lstm_model
        pred_layer = self._lstm_pred

        model.train()
        pred_layer.train()

        opt = torch.optim.AdamW(
            list(model.parameters()) + list(pred_layer.parameters()),
            lr=self.cfg.lstm.lr,
            weight_decay=self.cfg.lstm.weight_decay,
        )

        dev = self.cfg.lstm.device
        temperature = float(self.cfg.lstm.temperature)

        rng = np.random.default_rng(42)

        def make_batch(batch_items: List[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            seqs = []
            lens = []
            ys = []
            maxL = 1

            for sid, t in batch_items:
                seq = emb_seqs[sid]
                start = max(0, t - self.cfg.lstm.max_context_len)
                ctx = seq[start:t]
                if ctx.shape[0] == 0:
                    continue
                seqs.append(ctx)
                lens.append(ctx.shape[0])
                ys.append(seq[t])
                maxL = max(maxL, ctx.shape[0])

            B = len(seqs)
            D = emb_seqs[0].shape[1]
            x = np.zeros((B, maxL, D), dtype=np.float32)
            for i, ctx in enumerate(seqs):
                x[i, : ctx.shape[0], :] = ctx

            x_t = torch.from_numpy(x).to(dev)
            lengths_t = torch.tensor(lens, dtype=torch.long, device=dev)
            y_t = torch.from_numpy(np.vstack(ys).astype(np.float32)).to(dev)
            return x_t, lengths_t, y_t

        for epoch in range(1, self.cfg.lstm.epochs + 1):
            idx = rng.permutation(len(samples))
            samples_shuffled = [samples[i] for i in idx]

            steps = min(
                int(self.cfg.lstm.max_steps_per_epoch),
                int(math.ceil(len(samples_shuffled) / self.cfg.lstm.batch_size)),
            )

            total_loss = 0.0
            seen = 0

            pbar = tqdm(range(steps), desc=f"[Train] epoch {epoch}/{self.cfg.lstm.epochs}", unit="step")
            for step in pbar:
                batch_items = samples_shuffled[
                    step * self.cfg.lstm.batch_size : (step + 1) * self.cfg.lstm.batch_size
                ]
                if not batch_items:
                    continue

                x, lengths, y = make_batch(batch_items)
                if x.shape[0] <= 1:
                    continue

                packed = torch.nn.utils.rnn.pack_padded_sequence(
                    x, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = model(packed)
                out, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # (B, Lmax, H)

                # Last output (extract by actual length)
                idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(2))
                last = out.gather(1, idx).squeeze(1)  # (B, H)

                # first output
                first = out[:, 0, :]  # (B, H)

                if self.cfg.lstm.repr_mode == "delta":
                    rep = last - first
                else:
                    rep = last

                pred = pred_layer(rep)
                pred = F.normalize(pred, p=2, dim=1)
                y = F.normalize(y, p=2, dim=1)

                logits = (pred @ y.T) / temperature
                labels = torch.arange(logits.size(0), device=dev)
                loss = F.cross_entropy(logits, labels)

                opt.zero_grad(set_to_none=True)
                loss.backward()

                if self.cfg.lstm.grad_clip and self.cfg.lstm.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(pred_layer.parameters()),
                        max_norm=float(self.cfg.lstm.grad_clip),
                    )
                opt.step()

                total_loss += float(loss.item()) * x.shape[0]
                seen += int(x.shape[0])

                pbar.set_postfix(loss=f"{(total_loss / max(seen, 1)):.4f}", bs=int(x.shape[0]))

            avg_loss = total_loss / max(seen, 1)
            print(f"[LSTM SelfSup] epoch={epoch}  loss={avg_loss:.4f}  samples={seen}")

        model.eval()
        pred_layer.eval()

    def _build_embedding_sequences(self, segments_2d: Sequence[Sequence[str]]) -> List[np.ndarray]:
        emb_seqs: List[np.ndarray] = []

        for seg in tqdm(list(segments_2d), desc="[Build] embedding sequences", unit="seg"):
            seg = list(seg)
            if self.cfg.max_alerts_per_segment is not None and len(seg) > self.cfg.max_alerts_per_segment:
                seg = seg[: self.cfg.max_alerts_per_segment]

            texts = [
                clean_text(
                    s,
                    drop_placeholders=self.cfg.drop_placeholders,
                    drop_long_numbers=self.cfg.drop_long_numbers,
                    long_number_len=self.cfg.long_number_len,
                    drop_float_like=self.cfg.drop_float_like,
                )
                for s in seg
            ]
            texts = [t for t in texts if t]
            if len(texts) < self.cfg.lstm.min_segment_len:
                continue

            E = self.backend.encode(
                texts,
                batch_size=self.cfg.embed_batch_size,
                normalize=True,
                max_length=self.cfg.embed_max_length,
            )
            if E.shape[0] >= self.cfg.lstm.min_segment_len:
                emb_seqs.append(E.astype(np.float32))

        return emb_seqs

    def _build_transition_samples(self, emb_seqs: List[np.ndarray]) -> List[Tuple[int, int]]:
        rng = np.random.default_rng(123)
        samples: List[Tuple[int, int]] = []

        for sid, seq in tqdm(list(enumerate(emb_seqs)), desc="[Build] transition samples", unit="seq"):
            m = seq.shape[0]
            if m < self.cfg.lstm.min_segment_len:
                continue
            candidates = np.arange(1, m, dtype=np.int32)  # t = 1..m-1
            if candidates.size == 0:
                continue
            k = min(int(self.cfg.lstm.transitions_per_segment), int(candidates.size))
            chosen = rng.choice(candidates, size=k, replace=False)
            for t in chosen:
                samples.append((sid, int(t)))

        return samples

    def _encode_with_lstm(self, E: np.ndarray) -> np.ndarray:
        if not self._lstm_ready:
            self._init_lstm()

        import torch  # type: ignore

        model = self._lstm_model
        dev = self.cfg.lstm.device

        with torch.no_grad():
            x = torch.from_numpy(E.astype(np.float32)).unsqueeze(0).to(dev)  # (1, m, d)
            lengths = torch.tensor([x.size(1)], dtype=torch.long, device=dev)

            packed = torch.nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = model(packed)
            out, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # (1, m, H)

            last = out[0, lengths.item() - 1, :]  # (H,)
            first = out[0, 0, :]  # (H,)

            rep = (last - first) if self.cfg.lstm.repr_mode == "delta" else last
            v = rep.detach().cpu().numpy().astype(np.float32)
            v = l2_normalize_np(v[None, :])[0]
            return v

    def save_lstm(self, path: str) -> None:
        if not self._lstm_ready or self._lstm_model is None or self._lstm_pred is None:
            raise RuntimeError("LSTM not initialized.")
        import torch  # type: ignore

        state = {
            "lstm": self._lstm_model.state_dict(),
            "pred": self._lstm_pred.state_dict(),
            "cfg_dict": self._cfg_to_dict(),
        }
        torch.save(state, path)

    def load_lstm(self, path: str) -> None:
        import torch  # type: ignore

        state = torch.load(path, map_location=self.cfg.lstm.device)
        if not self._lstm_ready:
            self._init_lstm()
        self._lstm_model.load_state_dict(state["lstm"])
        self._lstm_pred.load_state_dict(state["pred"])
        self._lstm_model.eval()
        self._lstm_pred.eval()

    def _cfg_to_dict(self) -> dict:
        # Minimal save (does not rely on dataclass serialization)
        return {
            "model_name": self.cfg.model_name,
            "device": self.cfg.device,
            "drop_placeholders": self.cfg.drop_placeholders,
            "drop_long_numbers": self.cfg.drop_long_numbers,
            "long_number_len": self.cfg.long_number_len,
            "drop_float_like": self.cfg.drop_float_like,
            "embed_batch_size": self.cfg.embed_batch_size,
            "embed_max_length": self.cfg.embed_max_length,
            "sequence_encoder": self.cfg.sequence_encoder,
            "max_alerts_per_segment": self.cfg.max_alerts_per_segment,
            "lstm": self.cfg.lstm.__dict__.copy(),
        }


# =========================
# Utils: cosine similarity matrix
# =========================
def cosine_matrix(X: np.ndarray) -> np.ndarray:
    Xn = l2_normalize_np(X.copy())
    return np.clip(Xn @ Xn.T, -1.0, 1.0)


# =========================
# Main: verification test
# =========================
def main() -> None:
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

    cfg = HierarchicalSequenceEmbedderConfig(
        model_name="/home/chw/model/all-MiniLM-L6-v2",
        device=None,
        sequence_encoder="lstm_selfsup",
        drop_placeholders=True,
        drop_float_like=True,
        lstm=LSTMSelfSupConfig(
            epochs=3,  # Demo: increase for real large datasets
            batch_size=64,
            max_steps_per_epoch=200,
            transitions_per_segment=16,
            max_context_len=8,
            hidden_size=256,
            lr=1e-3,
            device="cuda",
        ),
    )

    emb = HierarchicalSequenceEmbedder(cfg)
    print(f"backend={emb.backend.mode}  text_dim={emb.backend.dim}  encoder={emb.cfg.sequence_encoder}")

    emb.fit(segments_2d)

    X = emb.encode_segments(segments_2d)
    sims = cosine_matrix(X)

    print("X.shape:", X.shape)
    print("cosine similarity matrix (seg_a, reversed(seg_a), seg_b, seg_c):")
    print(np.round(sims, 4))
    print("cos(seg_a, reversed(seg_a)) =", round(float(sims[0, 1]), 4))
    print("cos(seg_a, seg_b)          =", round(float(sims[0, 2]), 4))
    print("cos(seg_a, seg_c)          =", round(float(sims[0, 3]), 4))


if __name__ == "__main__":
    main()
