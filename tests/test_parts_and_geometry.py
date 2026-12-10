import numpy as np
import pytest

from cadretrieve.geometry import d2_descriptor, normalize, sample_points
from cadretrieve.parts import FAMILIES, TEXT_QUERIES, generate_dataset, load_parts, make_part, variant


@pytest.mark.parametrize("family", list(FAMILIES))
def test_every_family_builds_a_closed_solid(family):
    mesh, params, desc = make_part(family, seed=7)
    assert mesh.is_watertight and mesh.volume > 0
    assert isinstance(desc, str) and len(desc) > 10


def test_same_seed_same_part():
    a, _, da = make_part("l_bracket", 3)
    b, _, db = make_part("l_bracket", 3)
    assert da == db and np.allclose(a.volume, b.volume)


def test_mirror_and_scale_variants_stay_valid():
    mesh, _, _ = make_part("gusset_bracket", 1)
    rng = np.random.default_rng(0)
    for kind in ("mirror", "scale"):
        v = variant(mesh, kind, rng)
        assert v.is_watertight and v.volume > 0
    assert np.isclose(variant(mesh, "mirror", rng).volume, mesh.volume)


def test_normalize_puts_part_in_unit_sphere():
    mesh, _, _ = make_part("u_channel", 2)
    m = normalize(mesh)
    assert np.isclose(np.linalg.norm(m.vertices, axis=1).max(), 1.0)


def test_point_samples_and_d2():
    mesh, _, _ = make_part("round_flange", 0)
    pts = sample_points(mesh, 512)
    assert pts.shape == (512, 6)
    assert np.allclose(np.linalg.norm(pts[:, 3:], axis=1), 1, atol=1e-4)
    d2 = d2_descriptor(mesh)
    # D2 does not change when the part is mirrored
    d2m = d2_descriptor(variant(mesh, "mirror", np.random.default_rng(0)))
    assert np.dot(d2, d2m) > 0.99


def test_text_queries_cover_all_families():
    assert set(TEXT_QUERIES) == set(FAMILIES)


def test_generate_dataset_roundtrip(tmp_path):
    parts = generate_dataset(tmp_path, per_family=1)
    assert len(parts) == len(FAMILIES)
    assert load_parts(tmp_path / "parts.jsonl")[0] == parts[0]
    assert (tmp_path / "meshes" / f"{parts[0].part_id}.stl").exists()
