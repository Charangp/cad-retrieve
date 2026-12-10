"""Multi-view rendering of a part, the way an engineer looks at it in a CAD viewer.

Pure matplotlib (no OpenGL), so it runs headless on any laptop or server. Faces are shaded by a
directional light, which shows holes, ribs and slots clearly enough for an image model.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from .geometry import normalize  # noqa: E402

# (elevation, azimuth) in degrees: four isometric-style views around the part plus top and front
VIEWS = [(25, 45), (25, 135), (25, 225), (25, 315), (89, 0), (0, 0)]


def render_views(mesh: trimesh.Trimesh, size: int = 160, views=VIEWS) -> np.ndarray:
    """Return (n_views, size, size, 3) uint8 images."""
    m = normalize(mesh)
    tris = m.vertices[m.faces]
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    out = []
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    for elev, azim in views:
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        ax.set_axis_off()
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        # light follows the camera so every view is lit in the same way
        R = trimesh.transformations.euler_matrix(0, np.radians(-elev), np.radians(azim))[:3, :3]
        shade = np.clip(m.face_normals @ (R @ light), 0, 1) * 0.7 + 0.25
        colors = np.stack([shade * 0.55, shade * 0.62, shade * 0.75, np.ones_like(shade)], axis=1)
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors=colors, linewidths=0.2))
        lim = 0.75
        ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        out.append(img)
    plt.close(fig)
    return np.stack(out)


def contact_sheet(views: np.ndarray) -> np.ndarray:
    """All views of one part side by side, for galleries and debugging."""
    return np.concatenate(list(views), axis=1)
