"""Frozen encoders for rendered views and text, plus the trainable point-cloud encoder.

Two backends:
  * "pretrained" (default): DINOv2-small for images, all-MiniLM-L6-v2 for text (downloaded once from Hugging Face)
  * "offline": no downloads; simple image statistics and hashed bag-of-words. Useful for tests,
    for machines without internet, and as a sanity baseline.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import torch
import torch.nn as nn


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


# ---------------- image (multi-view) encoders ----------------

class DinoViewEncoder:
    """DINOv2 CLS features averaged over the views of one part."""

    name = "dinov2-small"

    def __init__(self, model_id: str = "facebook/dinov2-small", device=None):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device or get_device()
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, views: np.ndarray) -> np.ndarray:  # (V, H, W, 3) uint8
        inputs = self.proc(images=list(views), return_tensors="pt").to(self.device)
        cls = self.model(**inputs).last_hidden_state[:, 0]          # (V, 384)
        return _l2(cls.mean(0).float().cpu().numpy())


class SimpleViewEncoder:
    """No-download fallback: coarse silhouettes and gradient-orientation histograms per view."""

    name = "simple"

    def __call__(self, views: np.ndarray) -> np.ndarray:
        feats = []
        for v in views:
            g = v.mean(-1) / 255.0
            mask = (g < 0.97).astype(np.float32)                     # part vs white background
            small = mask.reshape(16, g.shape[0] // 16, 16, g.shape[1] // 16).mean((1, 3)).ravel()
            gy, gx = np.gradient(g)
            mag, ang = np.hypot(gx, gy), np.arctan2(gy, gx)
            hist, _ = np.histogram(ang, bins=12, range=(-np.pi, np.pi), weights=mag)
            feats.append(np.concatenate([small, hist / (hist.sum() + 1e-8)]))
        return _l2(np.concatenate(feats).astype(np.float32))


# ---------------- text encoders ----------------

class MiniLMTextEncoder:
    name = "all-MiniLM-L6-v2"

    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2", device=None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id, device=str(device or get_device()))

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


class HashingTextEncoder:
    """No-download fallback: hashed unigrams and bigrams."""

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z]+", t.lower())
            for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _l2(out)


def build_encoders(backend: str = "pretrained"):
    if backend == "pretrained":
        return DinoViewEncoder(), MiniLMTextEncoder()
    if backend == "offline":
        return SimpleViewEncoder(), HashingTextEncoder()
    raise ValueError(f"unknown backend {backend!r}")


# ---------------- trainable point-cloud encoder ----------------

class PointNet(nn.Module):
    """PointNet (Qi et al. 2017) on xyz + normals: shared per-point MLP, then max pooling.
    Max pooling makes it independent of point order; mirroring/rotation robustness comes from augmentation."""

    def __init__(self, in_dim: int = 6, out_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_dim, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 512, 1), nn.BatchNorm1d(512), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, pts: torch.Tensor) -> torch.Tensor:  # (B, N, 6)
        x = self.mlp(pts.transpose(1, 2)).max(dim=2).values
        return self.head(x)
