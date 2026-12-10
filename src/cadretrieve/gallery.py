"""Visual check of search results: each row = query, then its top results (green = same family)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _thumb(render_dir: Path, pid: str) -> np.ndarray:
    return np.load(render_dir / f"{pid}.npy")[0]  # first isometric view


def save_gallery(rows: list[tuple[str, str | None, list[dict]]], render_dir: Path, out: Path):
    """rows: (query label, query part id or None for text, results)."""
    k = max(len(r[2]) for r in rows)
    fig, axes = plt.subplots(len(rows), k + 1, figsize=(1.9 * (k + 1), 2.0 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, (label, qid, res) in enumerate(rows):
        ax = axes[i, 0]
        if qid is not None:
            ax.imshow(_thumb(render_dir, qid))
        ax.text(0.5, -0.08 if qid else 0.5, label, ha="center", va="top" if qid else "center",
                fontsize=7, wrap=True, transform=ax.transAxes)
        ax.set_axis_off()
        qfam = res[0].get("query_family")
        for j in range(k):
            ax = axes[i, j + 1]
            ax.set_axis_off()
            if j >= len(res):
                continue
            r = res[j]
            ax.imshow(_thumb(render_dir, r["part_id"]))
            ok = r["family"] == qfam
            ax.set_title(f"{r['family']}\n{r['score']:.2f}", fontsize=7, color="green" if ok else "red")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
