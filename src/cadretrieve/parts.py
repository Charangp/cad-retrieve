"""Procedural CAD part families.

Each family is a small parametric model, like a part template in a CAD system. Every generated part has
a watertight mesh, its parameters, a family label and a short engineering description, so we know the
ground truth for retrieval: parts of the same family are the "similar parts" an engineer would want.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh

SECTIONS = 40  # facets per circle; enough to look round, small enough to render fast


@dataclass
class Part:
    part_id: str
    family: str
    description: str
    params: dict = field(default_factory=dict)
    variant_of: str | None = None   # set for mirrored / scaled copies
    variant: str | None = None      # "mirror" or "scale"


# ---------- geometry helpers ----------

def _box(x, y, z, center=(0, 0, 0)):
    m = trimesh.creation.box(extents=(x, y, z))
    m.apply_translation(center)
    return m


def _cyl(r, h, center=(0, 0, 0), axis="z", sections=SECTIONS):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    if axis == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    elif axis == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
    m.apply_translation(center)
    return m


def _union(meshes):
    return trimesh.boolean.union(meshes, engine="manifold")


def _cut(body, tools):
    if not tools:
        return body
    return trimesh.boolean.difference([body] + list(tools), engine="manifold")


def _grid_holes(nx, ny, sx, sy, r, z, h, axis="z"):
    holes = []
    for i in range(nx):
        for j in range(ny):
            px = (i - (nx - 1) / 2) * sx
            py = (j - (ny - 1) / 2) * sy
            c = {"z": (px, py, z), "x": (z, px, py), "y": (px, z, py)}[axis]
            holes.append(_cyl(r, h, c, axis=axis))
    return holes


def _pick(rng, options):
    return options[rng.randrange(len(options))]


# ---------- families ----------
# Each function returns (mesh, params, description). Dimensions are in mm.

def flat_plate(rng):
    L, t = rng.uniform(60, 140), rng.uniform(3, 8)
    W = L * rng.uniform(0.35, 0.8)
    nx, ny = _pick(rng, [(2, 1), (2, 2), (3, 2), (4, 2)])
    r = rng.uniform(2.5, 5)
    body = _box(L, W, t)
    m = _cut(body, _grid_holes(nx, ny, L * 0.7 / max(nx - 1, 1), W * 0.55 / max(ny - 1, 1), r, 0, t * 3))
    n = nx * ny
    name = _pick(rng, ["flat mounting plate", "base plate", "rectangular cover plate", "flat plate"])
    desc = f"{name} with {n} through holes, {L:.0f} x {W:.0f} mm, {t:.0f} mm thick"
    return m, dict(L=L, W=W, t=t, holes=n, r=r), desc


def l_bracket(rng):
    a, b, w, t = rng.uniform(40, 90), rng.uniform(25, 70), rng.uniform(25, 60), rng.uniform(3, 7)
    base = _box(a, w, t, (a / 2, 0, t / 2))
    wall = _box(t, w, b, (t / 2, 0, b / 2))
    body = _union([base, wall])
    nh = _pick(rng, [1, 2])
    r = rng.uniform(2.5, 4.5)
    holes = [_cyl(r, t * 3, (a * 0.65, (k - (nh - 1) / 2) * w * 0.5, t / 2)) for k in range(nh)]
    nw = _pick(rng, [1, 2])
    holes += [_cyl(r, t * 3, (t / 2, (k - (nw - 1) / 2) * w * 0.5, b * 0.65), axis="x") for k in range(nw)]
    m = _cut(body, holes)
    name = _pick(rng, ["L-shaped mounting bracket", "angle bracket", "90 degree bracket", "L bracket"])
    desc = f"{name} with {nh + nw} holes, legs {a:.0f} and {b:.0f} mm, {w:.0f} mm wide"
    return m, dict(a=a, b=b, w=w, t=t, holes=nh + nw), desc


def gusset_bracket(rng):
    """L bracket stiffened by a triangular rib: a deliberately hard negative for l_bracket."""
    a, b, w, t = rng.uniform(40, 90), rng.uniform(30, 70), rng.uniform(30, 60), rng.uniform(3, 7)
    base = _box(a, w, t, (a / 2, 0, t / 2))
    wall = _box(t, w, b, (t / 2, 0, b / 2))
    # triangular rib in the xz-plane, centred in y
    rib_t = max(t, 3)
    tri = np.array([[t, 0], [a * 0.8, 0], [t, b * 0.8]])
    from shapely.geometry import Polygon

    poly = Polygon(tri)
    rib = trimesh.creation.extrude_polygon(poly, rib_t)
    rib.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
    rib.apply_translation((0, rib_t / 2, t))
    body = _union([base, wall, rib])
    r = rng.uniform(2.5, 4.5)
    holes = [_cyl(r, t * 3, (a * 0.75, s * w * 0.3, t / 2)) for s in (-1, 1)]
    m = _cut(body, holes)
    name = _pick(rng, ["gusseted angle bracket", "reinforced L bracket with rib", "stiffened corner bracket"])
    desc = f"{name}, legs {a:.0f} and {b:.0f} mm, {w:.0f} mm wide, 2 holes"
    return m, dict(a=a, b=b, w=w, t=t), desc


def u_channel(rng):
    L, W, H, t = rng.uniform(60, 150), rng.uniform(25, 60), rng.uniform(20, 50), rng.uniform(2.5, 6)
    base = _box(L, W, t, (0, 0, t / 2))
    s1 = _box(L, t, H, (0, -W / 2 + t / 2, H / 2))
    s2 = _box(L, t, H, (0, W / 2 - t / 2, H / 2))
    body = _union([base, s1, s2])
    n = _pick(rng, [0, 2, 3])
    holes = [_cyl(rng.uniform(2.5, 4), t * 3, ((k - (n - 1) / 2) * L * 0.3, 0, t / 2)) for k in range(n)]
    m = _cut(body, holes)
    name = _pick(rng, ["U-channel profile", "U-shaped rail", "C channel section"])
    desc = f"{name}, {L:.0f} mm long, {W:.0f} x {H:.0f} mm section" + (f", {n} holes in the base" if n else "")
    return m, dict(L=L, W=W, H=H, t=t, holes=n), desc


def round_flange(rng):
    D, t = rng.uniform(50, 120), rng.uniform(5, 14)
    bore = rng.uniform(0.2, 0.4) * D
    nb = _pick(rng, [4, 6, 8])
    rb = rng.uniform(2.5, 5)
    body = _cyl(D / 2, t)
    holes = [_cyl(bore / 2, t * 3)]
    pcd = (D / 2 + bore / 2) / 2 + D * 0.08
    for k in range(nb):
        ang = 2 * math.pi * k / nb
        holes.append(_cyl(rb, t * 3, (pcd * math.cos(ang), pcd * math.sin(ang), 0)))
    m = _cut(body, holes)
    name = _pick(rng, ["round flange", "circular mounting flange", "pipe flange"])
    desc = f"{name}, {D:.0f} mm diameter, {bore:.0f} mm centre bore, {nb} bolt holes on a circle"
    return m, dict(D=D, t=t, bore=bore, bolts=nb), desc


def stepped_shaft(rng):
    steps = _pick(rng, [2, 3, 4])
    parts, z = [], 0.0
    diams = sorted([rng.uniform(8, 30) for _ in range(steps)], reverse=True)
    rng.shuffle(diams) if rng.random() < 0.3 else None
    lengths = [rng.uniform(15, 45) for _ in range(steps)]
    for d, l in zip(diams, lengths):
        parts.append(_cyl(d / 2, l, (0, 0, z + l / 2)))
        z += l
    m = _union(parts)
    name = _pick(rng, ["stepped shaft", "turned shaft with shoulders", "multi-diameter axle"])
    desc = f"{name}, {steps} diameters from {min(diams):.0f} to {max(diams):.0f} mm, {z:.0f} mm long"
    return m, dict(steps=steps, length=z), desc


def bushing(rng):
    D, H = rng.uniform(15, 50), rng.uniform(10, 60)
    d = D * rng.uniform(0.45, 0.75)
    body = _cyl(D / 2, H)
    if rng.random() < 0.5:  # optional collar
        body = _union([body, _cyl(D * 0.7, H * 0.15, (0, 0, -H / 2 + H * 0.075))])
        name = _pick(rng, ["flanged bushing", "collar sleeve"])
    else:
        name = _pick(rng, ["plain bushing", "cylindrical sleeve", "spacer tube"])
    m = _cut(body, [_cyl(d / 2, H * 3)])
    desc = f"{name}, outer diameter {D:.0f} mm, bore {d:.0f} mm, {H:.0f} mm long"
    return m, dict(D=D, d=d, H=H), desc


def slotted_block(rng):
    L, W, H = rng.uniform(40, 100), rng.uniform(25, 60), rng.uniform(15, 40)
    sw = W * rng.uniform(0.25, 0.45)
    body = _box(L, W, H)
    slot = _box(L * 1.5, sw, H * 0.6, (0, 0, H / 2 - H * 0.3 + 0.01))
    tools = [slot]
    n = _pick(rng, [0, 2])
    tools += [_cyl(3, H * 3, (s * L * 0.38, 0, 0)) for s in (-1, 1)][:n]
    m = _cut(body, tools)
    name = _pick(rng, ["slotted block", "guide block with groove", "rectangular block with slot"])
    desc = f"{name}, {L:.0f} x {W:.0f} x {H:.0f} mm, {sw:.0f} mm wide slot"
    return m, dict(L=L, W=W, H=H, slot=sw), desc


def hex_standoff(rng):
    s, H = rng.uniform(6, 20), rng.uniform(10, 50)
    body = _cyl(s / math.sqrt(3), H, sections=6)
    m = _cut(body, [_cyl(s * 0.28, H * 3)])
    name = _pick(rng, ["hex standoff", "hexagonal spacer", "hex coupling nut"])
    desc = f"{name}, {s:.0f} mm across flats, {H:.0f} mm long, threaded bore"
    return m, dict(s=s, H=H), desc


FAMILIES = {
    "flat_plate": flat_plate,
    "l_bracket": l_bracket,
    "gusset_bracket": gusset_bracket,
    "u_channel": u_channel,
    "round_flange": round_flange,
    "stepped_shaft": stepped_shaft,
    "bushing": bushing,
    "slotted_block": slotted_block,
    "hex_standoff": hex_standoff,
}

# Held-out natural-language queries, written differently from the training descriptions,
# used to test text -> part search. Relevant answer = any part of that family.
TEXT_QUERIES = {
    "flat_plate": "thin rectangular sheet with bolt holes",
    "l_bracket": "corner bracket bent at a right angle for wall mounting",
    "gusset_bracket": "angle bracket with a triangular stiffening web",
    "u_channel": "long profile with two side walls and a floor",
    "round_flange": "disc with a bolt circle to connect two pipes",
    "stepped_shaft": "rotating axle with several shoulders",
    "bushing": "hollow cylinder used as a bearing sleeve",
    "slotted_block": "solid block with a groove cut along the top",
    "hex_standoff": "six-sided spacer for circuit boards",
}


def make_part(family: str, seed: int) -> tuple[trimesh.Trimesh, dict, str]:
    rng = random.Random(seed)
    for _ in range(5):  # rare boolean failures: retry with new parameters
        mesh, params, desc = FAMILIES[family](rng)
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces) > 0:
            mesh.merge_vertices()
            return mesh, params, desc
    raise RuntimeError(f"could not build {family} seed {seed}")


def variant(mesh: trimesh.Trimesh, kind: str, rng: np.random.Generator) -> trimesh.Trimesh:
    """Mirrored or non-uniformly scaled copy: the same part in an engineer's eyes."""
    m = mesh.copy()
    if kind == "mirror":
        T = np.eye(4)
        T[0, 0] = -1
        m.apply_transform(T)  # trimesh flips the face winding for reflections itself
    elif kind == "scale":
        s = rng.uniform(0.8, 1.25, size=3)
        T = np.diag([*s, 1.0])
        m.apply_transform(T)
    else:
        raise ValueError(kind)
    return m


def generate_dataset(out_dir: Path, per_family: int = 40, seed: int = 0) -> list[Part]:
    out_dir = Path(out_dir)
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    parts = []
    for fi, fam in enumerate(FAMILIES):
        for k in range(per_family):
            pid = f"{fam}_{k:03d}"
            mesh, params, desc = make_part(fam, seed * 100_000 + fi * 1000 + k)
            mesh.export(out_dir / "meshes" / f"{pid}.stl")
            parts.append(Part(pid, fam, desc, {k2: round(float(v), 2) for k2, v in params.items()}))
    save_parts(parts, out_dir / "parts.jsonl")
    return parts


def save_parts(parts: list[Part], path: Path):
    with open(path, "w") as f:
        for p in parts:
            f.write(json.dumps(asdict(p)) + "\n")


def load_parts(path: Path) -> list[Part]:
    with open(path) as f:
        return [Part(**json.loads(line)) for line in f if line.strip()]
