"""Contrastive alignment of geometry, rendered views and text in one shared embedding space.

CLIP-style: the three embeddings of the same part are pulled together, embeddings of different
parts in the batch are pushed apart (symmetric InfoNCE). Image and text encoders stay frozen; we train
the PointNet and two small projection heads, which is cheap enough for a laptop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import PointNet, get_device


def _proj(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 512), nn.ReLU(), nn.Linear(512, out_dim))


class TriModal(nn.Module):
    def __init__(self, view_dim: int, text_dim: int, dim: int = 256):
        super().__init__()
        self.geo = PointNet(out_dim=dim)
        self.view = _proj(view_dim, dim)
        self.text = _proj(text_dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def embed_geo(self, pts):
        return F.normalize(self.geo(pts), dim=-1)

    def embed_view(self, v):
        return F.normalize(self.view(v), dim=-1)

    def embed_text(self, t):
        return F.normalize(self.text(t), dim=-1)


def info_nce(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    logits = scale * a @ b.t()
    target = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def augment(pts: torch.Tensor, mirror: bool = True) -> torch.Tensor:
    """Random rotation about the vertical axis, optional mirroring, anisotropic scale and jitter.
    Teaches the geometry encoder that a mirrored or stretched bracket is still the same kind of part."""
    B = pts.shape[0]
    th = torch.rand(B, device=pts.device) * 2 * math.pi
    c, s = torch.cos(th), torch.sin(th)
    R = torch.zeros(B, 3, 3, device=pts.device)
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
    if mirror:
        flip = torch.where(torch.rand(B, device=pts.device) < 0.5, -1.0, 1.0)
        R[:, 0, :] *= flip[:, None]
    S = torch.diag_embed(torch.empty(B, 3, device=pts.device).uniform_(0.8, 1.25))
    xyz = pts[..., :3] @ (R @ S).transpose(1, 2)
    xyz = xyz / xyz.norm(dim=-1).amax(dim=1).clamp_min(1e-6)[:, None, None]
    nrm = F.normalize(pts[..., 3:] @ torch.linalg.inv(R @ S), dim=-1)  # normals transform with inverse-transpose
    xyz = xyz + 0.005 * torch.randn_like(xyz)
    return torch.cat([xyz, nrm], dim=-1)


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    dim: int = 256
    mirror_aug: bool = True
    seed: int = 0


def train(points: np.ndarray, views: np.ndarray, texts: np.ndarray, cfg: TrainConfig, log=print) -> TriModal:
    torch.manual_seed(cfg.seed)
    device = get_device()
    model = TriModal(views.shape[1], texts.shape[1], cfg.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    P, V, T = (torch.tensor(x, dtype=torch.float32) for x in (points, views, texts))
    n = len(P)
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n - 1, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 4:
                continue
            p = augment(P[idx].to(device), cfg.mirror_aug)
            g, v, t = model.embed_geo(p), model.embed_view(V[idx].to(device)), model.embed_text(T[idx].to(device))
            scale = model.logit_scale.exp().clamp(max=100)
            loss = info_nce(g, v, scale) + info_nce(g, t, scale) + info_nce(v, t, scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, steps = total + loss.item(), steps + 1
        sched.step()
        if ep % 10 == 0 or ep == cfg.epochs - 1:
            log(f"epoch {ep:3d}  loss {total / max(steps, 1):.3f}")
    return model.eval()


@torch.no_grad()
def embed_all(model: TriModal, points=None, views=None, texts=None, batch: int = 256) -> dict:
    device = next(model.parameters()).device
    out = {}
    for key, arr, fn in (("geo", points, model.embed_geo), ("view", views, model.embed_view),
                         ("text", texts, model.embed_text)):
        if arr is None:
            continue
        chunks = [fn(torch.tensor(arr[i:i + batch], dtype=torch.float32, device=device)).cpu().numpy()
                  for i in range(0, len(arr), batch)]
        out[key] = np.concatenate(chunks)
    return out
