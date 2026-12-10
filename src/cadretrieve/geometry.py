"""Loading meshes, normalising them and turning them into point clouds and shape descriptors."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

MESH_SUFFIXES = {".stl", ".obj", ".ply", ".off", ".glb"}
STEP_SUFFIXES = {".step", ".stp"}


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load a mesh file. STEP files need the optional `cadquery` package to be tessellated first."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in STEP_SUFFIXES:
        try:
            import cadquery as cq  # optional dependency
        except ImportError as e:
            raise ImportError("Reading STEP needs: pip install cadquery") from e
        shape = cq.importers.importStep(str(path))
        verts, tris = shape.val().tessellate(0.1)
        return trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris, process=True)
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"no triangles in {path}")
    return mesh


def normalize(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Centre the part and scale it into the unit sphere. Retrieval should not depend on units or position."""
    m = mesh.copy()
    m.apply_translation(-m.bounding_box.centroid)
    r = np.linalg.norm(m.vertices, axis=1).max()
    if r > 0:
        m.apply_scale(1.0 / r)
    return m


def sample_points(mesh: trimesh.Trimesh, n: int = 1024, seed: int = 0) -> np.ndarray:
    """Area-weighted surface samples with their normals: (n, 6) = xyz + normal."""
    m = normalize(mesh)
    pts, face_idx = trimesh.sample.sample_surface(m, n, seed=seed)
    normals = m.face_normals[face_idx]
    return np.hstack([pts, normals]).astype(np.float32)


def d2_descriptor(mesh: trimesh.Trimesh, n_pairs: int = 20000, bins: int = 64, seed: int = 0) -> np.ndarray:
    """Classic D2 shape distribution (Osada et al. 2002): histogram of distances between random surface
    points. No learning; used as a baseline. Invariant to rotation and mirroring by construction."""
    m = normalize(mesh)
    pts, _ = trimesh.sample.sample_surface(m, 2 * n_pairs, seed=seed)
    d = np.linalg.norm(pts[:n_pairs] - pts[n_pairs:], axis=1)
    h, _ = np.histogram(d, bins=bins, range=(0, 2))
    h = h.astype(np.float32)
    return h / (np.linalg.norm(h) + 1e-8)
