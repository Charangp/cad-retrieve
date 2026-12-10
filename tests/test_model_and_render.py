import numpy as np
import torch

from cadretrieve.encoders import HashingTextEncoder, PointNet, SimpleViewEncoder
from cadretrieve.model import TrainConfig, augment, embed_all, info_nce, train
from cadretrieve.parts import make_part
from cadretrieve.render import render_views


def test_render_views_shape():
    mesh, _, _ = make_part("hex_standoff", 0)
    v = render_views(mesh, size=96)
    assert v.shape == (6, 96, 96, 3) and v.dtype == np.uint8
    assert v.min() < 200  # the part is visible, not an empty white image


def test_offline_encoders_are_normalised():
    mesh, _, _ = make_part("bushing", 0)
    f = SimpleViewEncoder()(render_views(mesh, size=96))
    assert np.isclose(np.linalg.norm(f), 1, atol=1e-5)
    t = HashingTextEncoder()(["angle bracket with two holes", "round flange"])
    assert t.shape == (2, 512) and np.allclose(np.linalg.norm(t, axis=1), 1, atol=1e-5)


def test_pointnet_ignores_point_order():
    net = PointNet(out_dim=32).eval()
    x = torch.randn(2, 128, 6)
    perm = torch.randperm(128)
    assert torch.allclose(net(x), net(x[:, perm]), atol=1e-5)


def test_augment_keeps_points_normalised():
    x = torch.randn(4, 256, 6)
    x[..., 3:] = torch.nn.functional.normalize(x[..., 3:], dim=-1)
    y = augment(x)
    assert torch.allclose(y[..., :3].norm(dim=-1).amax(dim=1), torch.ones(4), atol=0.05)
    assert torch.allclose(y[..., 3:].norm(dim=-1), torch.ones(4, 256), atol=1e-4)


def test_info_nce_prefers_matching_pairs():
    a = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    good = info_nce(a, a, torch.tensor(10.0))
    bad = info_nce(a, a.roll(1, 0), torch.tensor(10.0))
    assert good < bad


def test_tiny_training_run_lowers_loss():
    rng = np.random.default_rng(0)
    n = 16
    pts = rng.normal(size=(n, 128, 6)).astype(np.float32)
    pts[..., 3:] /= np.linalg.norm(pts[..., 3:], axis=-1, keepdims=True)
    views, texts = rng.normal(size=(n, 20)).astype(np.float32), rng.normal(size=(n, 12)).astype(np.float32)
    losses = []
    model = train(pts, views, texts, TrainConfig(epochs=12, batch_size=8, dim=32),
                  log=lambda s: losses.append(float(s.split()[-1])))
    assert losses[-1] < losses[0]
    e = embed_all(model, pts, views, texts)
    assert e["geo"].shape == (n, 32) and np.allclose(np.linalg.norm(e["text"], axis=1), 1, atol=1e-5)
