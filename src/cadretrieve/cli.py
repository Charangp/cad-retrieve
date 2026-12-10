"""Command line: python -m cadretrieve <command> --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _gallery(args):
    from .gallery import save_gallery
    from .parts import TEXT_QUERIES
    from .pipeline import SearchIndex

    idx = SearchIndex(args.data, args.backend, args.model)
    F = np.load(Path(args.data) / f"features_{args.backend}.npz")
    rows, seen = [], set()
    for i in np.flatnonzero(F["is_test"]):
        fam = str(F["families"][i])
        if fam in seen:
            continue
        seen.add(fam)
        sims = idx.parts_emb @ idx.parts_emb[i]
        sims[i] = -np.inf
        res = [{"part_id": str(idx.ids[j]), "family": str(idx.families[j]), "score": float(sims[j]),
                "query_family": fam} for j in np.argsort(-sims)[:5]]
        rows.append((f"query: {idx.ids[i]}", str(idx.ids[i]), res))
    out = Path(args.out)
    save_gallery(rows, Path(args.data) / "renders", out / "gallery_part_search.png")
    trows = []
    for fam, q in TEXT_QUERIES.items():
        res = idx.by_text(q, 5)
        for r in res:
            r["query_family"] = fam
        trows.append((f'"{q}"', None, res))
    save_gallery(trows, Path(args.data) / "renders", out / "gallery_text_search.png")
    print(f"saved galleries in {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cadretrieve", description="Multimodal search for similar CAD parts")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default="data")
        p.add_argument("--backend", default="pretrained", choices=["pretrained", "offline"])
        p.add_argument("--model", default=None, help="default: models/model_<backend>.pt")
        p.add_argument("--out", default="results")

    g = sub.add_parser("generate", help="build the procedural CAD part library")
    g.add_argument("--data", default="data")
    g.add_argument("--per-family", type=int, default=40)
    g.add_argument("--seed", type=int, default=0)

    im = sub.add_parser("import", help="use your own meshes (STL/OBJ/PLY, STEP with cadquery) instead")
    im.add_argument("--src", required=True, help="folder; subfolder names are used as family labels")
    im.add_argument("--data", default="data")

    common(sub.add_parser("featurize", help="render views, sample points, encode views and text"))
    t = sub.add_parser("train", help="train the shared embedding")
    common(t)
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--no-mirror-aug", action="store_true")
    common(sub.add_parser("evaluate", help="metrics, report.md and result galleries"))
    s = sub.add_parser("search", help="query by text or by a mesh file")
    common(s)
    s.add_argument("--text")
    s.add_argument("--part")
    s.add_argument("-k", type=int, default=5)
    sv = sub.add_parser("serve", help="FastAPI search service")
    common(sv)
    sv.add_argument("--port", type=int, default=8000)
    a = sub.add_parser("all", help="generate + featurize + train + evaluate")
    common(a)
    a.add_argument("--per-family", type=int, default=40)
    a.add_argument("--epochs", type=int, default=80)

    args = ap.parse_args(argv)
    if getattr(args, "model", "x") is None:
        args.model = f"models/model_{args.backend}.pt"

    from . import pipeline
    from .model import TrainConfig

    if args.cmd in ("generate", "all"):
        from .parts import generate_dataset

        parts = generate_dataset(Path(args.data), args.per_family, getattr(args, "seed", 0))
        print(f"generated {len(parts)} parts in {args.data}")
    if args.cmd == "import":
        from .importer import import_folder

        import_folder(Path(args.src), Path(args.data))
    if args.cmd in ("featurize", "all"):
        pipeline.featurize(Path(args.data), args.backend)
    if args.cmd in ("train", "all"):
        cfg = TrainConfig(epochs=args.epochs, mirror_aug=not getattr(args, "no_mirror_aug", False))
        pipeline.train_model(Path(args.data), args.backend, Path(args.model).parent, cfg)
    if args.cmd in ("evaluate", "all"):
        pipeline.evaluate(Path(args.data), args.backend, Path(args.model), Path(args.out))
        _gallery(args)
    if args.cmd == "search":
        idx = pipeline.SearchIndex(args.data, args.backend, args.model)
        if args.text:
            res = idx.by_text(args.text, args.k)
        elif args.part:
            from .geometry import load_mesh

            res = idx.by_mesh(load_mesh(args.part), args.k)
        else:
            raise SystemExit("give --text or --part")
        print(json.dumps(res, indent=2))
    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.data, args.backend, args.model), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
