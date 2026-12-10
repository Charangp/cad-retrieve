"""Bring your own CAD library, for example a chunk of the ABC dataset (OBJ) or exported STL files.

Layout:  src/<family>/<name>.stl   (family = subfolder name, used only for evaluation)
Optional src/descriptions.csv with columns  file,description  (otherwise the file name is the text).
"""
from __future__ import annotations

import csv
from pathlib import Path

from .geometry import MESH_SUFFIXES, STEP_SUFFIXES, load_mesh
from .parts import Part, save_parts


def import_folder(src: Path, data_dir: Path):
    src, data_dir = Path(src), Path(data_dir)
    (data_dir / "meshes").mkdir(parents=True, exist_ok=True)
    texts = {}
    if (src / "descriptions.csv").exists():
        with open(src / "descriptions.csv") as f:
            texts = {r["file"]: r["description"] for r in csv.DictReader(f)}
    parts = []
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in MESH_SUFFIXES | STEP_SUFFIXES:
            continue
        try:
            mesh = load_mesh(path)
        except Exception as e:  # skip broken files, report them
            print(f"skip {path.name}: {e}")
            continue
        family = path.parent.name if path.parent != src else "unknown"
        pid = f"{family}_{path.stem}".replace(" ", "_")
        mesh.export(data_dir / "meshes" / f"{pid}.stl")
        desc = texts.get(path.name, path.stem.replace("_", " "))
        parts.append(Part(pid, family, desc))
    save_parts(parts, data_dir / "parts.jsonl")
    print(f"imported {len(parts)} parts into {data_dir}")
