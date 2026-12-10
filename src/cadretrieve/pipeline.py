"""End-to-end steps: featurize -> train -> evaluate -> search. Each step reads and writes plain files."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .encoders import build_encoders
from .geometry import d2_descriptor, load_mesh, sample_points
from .metrics import cosine_rank, mean_average_precision, precision_at_k, rank_of, recall_at_k
from .model import TrainConfig, TriModal, embed_all, train
from .parts import TEXT_QUERIES, load_parts, variant
from .render import render_views


def split_ids(parts, test_frac: float = 0.25, seed: int = 0) -> np.ndarray:
    """Per-family split, so every family appears in train and test."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(parts), bool)
    fams = np.array([p.family for p in parts])
    for f in np.unique(fams):
        idx = np.flatnonzero(fams == f)
        rng.shuffle(idx)
        is_test[idx[: max(1, int(round(len(idx) * test_frac)))]] = True
    return is_test


def _features_for_mesh(mesh, view_enc, n_points, seed, render_dir=None, key=None):
    if render_dir is not None and (render_dir / f"{key}.npy").exists():
        views = np.load(render_dir / f"{key}.npy")
    else:
        views = render_views(mesh)
        if render_dir is not None:
            np.save(render_dir / f"{key}.npy", views)
    return sample_points(mesh, n_points, seed), d2_descriptor(mesh, seed=seed), view_enc(views)


def featurize(data_dir: Path, backend: str = "pretrained", n_points: int = 1024, log=print) -> Path:
    data_dir = Path(data_dir)
    parts = load_parts(data_dir / "parts.jsonl")
    view_enc, text_enc = build_encoders(backend)
    render_dir = data_dir / "renders"
    render_dir.mkdir(exist_ok=True)
    is_test = split_ids(parts)
    P, D2, V = [], [], []
    t0 = time.time()
    for i, p in enumerate(parts):
        mesh = load_mesh(data_dir / "meshes" / f"{p.part_id}.stl")
        pts, d2, vf = _features_for_mesh(mesh, view_enc, n_points, i, render_dir, p.part_id)
        P.append(pts), D2.append(d2), V.append(vf)
        if (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(parts)} parts  ({time.time() - t0:.0f}s)")
    out = dict(
        ids=np.array([p.part_id for p in parts]), families=np.array([p.family for p in parts]),
        descriptions=np.array([p.description for p in parts]), is_test=is_test,
        points=np.stack(P), d2=np.stack(D2), views=np.stack(V),
        texts=text_enc([p.description for p in parts]),
        query_families=np.array(list(TEXT_QUERIES)), query_texts=text_enc(list(TEXT_QUERIES.values())),
    )
    # Mirrored and stretched copies of every test part: would an engineer's "same part" be found?
    rng = np.random.default_rng(1)
    for kind in ("mirror", "scale"):
        VP, VD, VV = [], [], []
        for i in np.flatnonzero(is_test):
            mesh = variant(load_mesh(data_dir / "meshes" / f"{parts[i].part_id}.stl"), kind, rng)
            pts, d2, vf = _features_for_mesh(mesh, view_enc, n_points, 10_000 + i, render_dir,
                                             f"{parts[i].part_id}__{kind}")
            VP.append(pts), VD.append(d2), VV.append(vf)
        out[f"{kind}_points"], out[f"{kind}_d2"], out[f"{kind}_views"] = np.stack(VP), np.stack(VD), np.stack(VV)
    path = data_dir / f"features_{backend}.npz"
    np.savez_compressed(path, **out)
    log(f"saved {path}  views dim {out['views'].shape[1]}, text dim {out['texts'].shape[1]}")
    return path


def train_model(data_dir: Path, backend: str, model_dir: Path, cfg: TrainConfig, log=print) -> Path:
    F = np.load(Path(data_dir) / f"features_{backend}.npz")
    tr = ~F["is_test"]
    log(f"training on {tr.sum()} parts, {F['is_test'].sum()} held out")
    model = train(F["points"][tr], F["views"][tr], F["texts"][tr], cfg, log=log)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"model_{backend}.pt"
    torch.save({"state": model.state_dict(), "view_dim": F["views"].shape[1], "text_dim": F["texts"].shape[1],
                "dim": cfg.dim, "config": cfg.__dict__}, path)
    log(f"saved {path}")
    return path


def load_model(path: Path) -> TriModal:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TriModal(ck["view_dim"], ck["text_dim"], ck["dim"])
    m.load_state_dict(ck["state"])
    return m.eval()


def _fused(e):
    x = e["geo"] + e["view"]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def evaluate(data_dir: Path, backend: str, model_path: Path, out_dir: Path, log=print) -> dict:
    F = np.load(Path(data_dir) / f"features_{backend}.npz")
    model = load_model(model_path)
    te = F["is_test"]
    fam = F["families"][te]
    emb = embed_all(model, F["points"][te], F["views"][te], F["texts"][te])
    spaces = {
        "D2 shape histogram (no learning)": F["d2"][te],
        "Rendered views, frozen image encoder": F["views"][te],
        "Geometry (trained PointNet)": emb["geo"],
        "Views (trained projection)": emb["view"],
        "Geometry + views (fused)": _fused(emb),
    }
    results = {"backend": backend, "n_test_parts": int(te.sum()), "part_to_part": {}, "invariance": {}}
    for name, X in spaces.items():
        lab = fam[cosine_rank(X, X, exclude_self=True)][:, :-1]  # drop the excluded self at the end
        results["part_to_part"][name] = {
            "recall@1": recall_at_k(lab, fam, 1), "precision@5": precision_at_k(lab, fam, 5),
            "mAP": mean_average_precision(lab, fam)}

    # Invariance: query with the mirrored / stretched copy, where does the original part rank?
    for kind in ("mirror", "scale"):
        ve = embed_all(model, F[f"{kind}_points"], F[f"{kind}_views"])
        cand = {
            "D2 shape histogram (no learning)": (F[f"{kind}_d2"], F["d2"][te]),
            "Rendered views, frozen image encoder": (F[f"{kind}_views"], F["views"][te]),
            "Geometry (trained PointNet)": (ve["geo"], emb["geo"]),
            "Geometry + views (fused)": (_fused(ve), _fused(emb)),
        }
        results["invariance"][kind] = {}
        for name, (q, X) in cand.items():
            r = rank_of(cosine_rank(q, X), np.arange(len(X)))
            results["invariance"][kind][name] = {"top1": float((r == 1).mean()), "median_rank": float(np.median(r))}

    # Text -> part with held-out phrasings
    tq = embed_all(model, texts=F["query_texts"])["text"]
    target = _fused(emb)
    ranking = cosine_rank(tq, target)
    lab = fam[ranking]
    qf = F["query_families"]
    results["text_to_part"] = {"precision@5": precision_at_k(lab, qf, 5), "mAP": mean_average_precision(lab, qf),
                               "per_query": {str(f): [str(x) for x in lab[i, :5]] for i, f in enumerate(qf)}}
    # zero-learning text baseline: description embeddings of the indexed parts (needs metadata to exist)
    lab_txt = fam[cosine_rank(F["query_texts"], F["texts"][te])]
    results["text_to_part"]["baseline_description_match_mAP"] = mean_average_precision(lab_txt, qf)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "report.md").write_text(report_markdown(results))
    log(report_markdown(results))
    return results


def report_markdown(r: dict) -> str:
    lines = [f"Backend: `{r['backend']}`, {r['n_test_parts']} held-out test parts.\n",
             "**Part -> part search** (relevant = same part family)\n",
             "| Representation | Recall@1 | Precision@5 | mAP |", "|---|---|---|---|"]
    for k, v in r["part_to_part"].items():
        lines.append(f"| {k} | {v['recall@1']:.2f} | {v['precision@5']:.2f} | {v['mAP']:.2f} |")
    lines += ["", "**Find the same part after it was mirrored or stretched** (rank of the original)\n",
              "| Representation | Mirror: top-1 | Mirror: median rank | Stretch: top-1 | Stretch: median rank |",
              "|---|---|---|---|---|"]
    for k in r["invariance"]["mirror"]:
        m, s = r["invariance"]["mirror"][k], r["invariance"]["scale"][k]
        lines.append(f"| {k} | {m['top1']:.2f} | {m['median_rank']:.0f} | {s['top1']:.2f} | {s['median_rank']:.0f} |")
    t = r["text_to_part"]
    lines += ["", "**Text -> part search** with phrasings never seen in training\n",
              f"Learned shared space (text searched against geometry + views only): precision@5 "
              f"{t['precision@5']:.2f}, mAP {t['mAP']:.2f}. "
              f"Matching against the parts' own descriptions: mAP {t['baseline_description_match_mAP']:.2f}.", ""]
    return "\n".join(lines)


class SearchIndex:
    """Everything needed to answer a query: the trained model, encoders and the embedded part library."""

    def __init__(self, data_dir: Path, backend: str, model_path: Path):
        self.data_dir = Path(data_dir)
        F = np.load(self.data_dir / f"features_{backend}.npz")
        self.ids, self.families, self.descriptions = F["ids"], F["families"], F["descriptions"]
        self.model = load_model(model_path)
        e = embed_all(self.model, F["points"], F["views"])
        self.parts_emb = _fused(e)
        self.view_enc, self.text_enc = build_encoders(backend)

    def _top(self, q, k):
        sims = self.parts_emb @ q
        order = np.argsort(-sims)[:k]
        return [{"part_id": str(self.ids[i]), "family": str(self.families[i]),
                 "description": str(self.descriptions[i]), "score": round(float(sims[i]), 3)} for i in order]

    def by_text(self, text: str, k: int = 5):
        t = embed_all(self.model, texts=self.text_enc([text]))["text"][0]
        return self._top(t, k)

    def by_mesh(self, mesh, k: int = 5):
        pts, _, vf = _features_for_mesh(mesh, self.view_enc, 1024, 0)
        e = embed_all(self.model, pts[None], vf[None])
        return self._top(_fused(e)[0], k)
