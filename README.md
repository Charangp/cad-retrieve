# CADRetrieve: multimodal search for similar CAD parts

**Give it a part or a sentence like "angle bracket with a triangular stiffening web" and it finds the most similar parts in a library.**

Engineers often design a new bracket, spacer or flange although an almost identical part already exists somewhere in
the PDM system. Every duplicate means a new drawing, a new supplier quote and one more item to manage. Searching by file
name rarely helps, because names are inconsistent and often meaningless. This project searches by **what the part is**:
its 3D geometry, how it looks, and how people describe it.

<p align="center"><img src="results/offline/gallery_part_search.png" width="720"><br>
<em>Part search on held-out parts. Left: query. Right: top 5 results (green = same part family, red = different).</em></p>

## How it works

Each part is described in three ways and all three are mapped into **one shared embedding space**:

| Modality | What goes in | Encoder |
|---|---|---|
| Geometry | 1,024 surface points with normals, sampled from the mesh | **PointNet**, trained here |
| Appearance | 6 rendered views (4 isometric, top, front), like a CAD viewer | **DINOv2-small**, frozen, + trained projection |
| Text | the part's engineering description | **all-MiniLM-L6-v2**, frozen, + trained projection |

Training is CLIP-style **contrastive learning** (symmetric InfoNCE): the geometry, views and text of the same part are
pulled together, other parts in the batch are pushed apart. Only the PointNet and two small projection heads are
trained, so it runs on a laptop in minutes.

To make the geometry encoder see a mirrored or stretched bracket as the *same kind* of part, training uses random
rotations, mirroring and non-uniform scaling of the point cloud.

At search time a part is represented by **geometry + views** (no text needed, because new designs often have no good
name yet). A text query is embedded with the text branch and compared against the same space.

```
STL / OBJ / STEP ──► normalise ──┬─► point cloud ──► PointNet ─────────────┐
                                 └─► 6 renders ──► DINOv2 ──► projection ──┼─► shared space ──► cosine search
description / query text ──────────► MiniLM ──────► projection ────────────┘
```

## Data

There is a procedural generator with **9 part families** that mimics a mechanical part library: flat plates,
L-brackets, **gusseted brackets** (a deliberately hard negative for L-brackets), U-channels, round flanges, stepped
shafts, bushings, slotted blocks and hex standoffs. Every part has random dimensions, hole counts and features, a
watertight mesh (`trimesh` + `manifold3d` booleans) and a written description like *"angle bracket with 3 holes, legs 62
and 41 mm, 35 mm wide"*.

Why synthetic first: the ground truth is known exactly, so the evaluation is trustworthy. Real libraries can be
plugged in with `cadretrieve import` (for example a chunk of the [ABC dataset](https://deep-geometry.github.io/abc-dataset/)
as OBJ files, or your own STL/STEP exports).

## Evaluation

* **Part to part**: 360 parts (40 per family), 270 for training, 90 held out. Every held-out part is used as a query
  against the other held-out parts; a result is relevant if it is from the same family. Metrics: Recall@1, Precision@5,
  mean average precision (mAP).
* **Invariance**: each held-out part is mirrored and, separately, stretched by 0.8 to 1.25 per axis. The copy is the
  query: is the original part found first?
* **Text to part**: one query per family, **written differently from all training descriptions**
  (e.g. "corner bracket bent at a right angle for wall mounting").
* Baselines: the classic **D2 shape distribution** (no learning) and the frozen image features alone.

## Results

### Offline backend (no downloads), run on CPU

These numbers come from `results/offline/report.md`. The offline backend replaces DINOv2 and MiniLM with simple image
statistics and hashed words, so the comparison shows what the trained geometry encoder adds on its own.

| Representation | Recall@1 | Precision@5 | mAP |
|---|---|---|---|
| D2 shape histogram (no learning) | 0.69 | 0.56 | 0.49 |
| Rendered views, simple features | 0.74 | 0.63 | 0.64 |
| **Geometry (trained PointNet)** | **0.99** | **0.93** | **0.91** |
| Views (trained projection) | 0.93 | 0.81 | 0.79 |
| Geometry + views (fused) | 0.98 | 0.91 | 0.87 |

| Find the original after it was... | Mirrored: top-1 | Stretched: top-1 |
|---|---|---|
| D2 shape histogram | 0.86 | 0.34 |
| Rendered views, simple features | 0.80 | 0.51 |
| Geometry (trained PointNet) | 0.84 | 0.59 |

Text to part with unseen phrasings: mAP 0.52 (vs 0.42 when matching the query directly against the stored descriptions).

### Pretrained backend (DINOv2 + MiniLM)

Run `bash scripts/run_all.sh` (about 10 to 20 minutes on a MacBook M-series). The tables are written to
`results/pretrained/report.md`, together with both galleries.

## What I learned

* **Learned geometry beats hand-made descriptors by a lot.** Contrastive training lifts mAP from 0.49 (D2) to 0.91,
  with only 270 training parts and no family labels used in training.
* **The hard cases are the ones engineers would also argue about.** Most mistakes in the top 5 are bushings vs hex
  standoffs (both are short tubes with a bore). Once rendered views are added, L-brackets and gusseted brackets also get
  mixed up, because one thin rib is the only difference. The gallery makes this visible at once.
* **Mirroring is easy, stretching is hard.** Mirrored copies are found first in most cases, but after non-uniform
  stretching the original is top-1 only about 60% of the time, because a stretched part also looks like its larger
  siblings. For real part reuse this matters: a 50 mm and a 60 mm bracket may or may not be "the same part", so
  dimensions should probably be a filter on top of the embedding, not part of it.
* **Text needs real language understanding.** With hashed words, "hollow cylinder used as a bearing sleeve" finds
  flanges, because the words do not overlap with "bushing". This is exactly what the pretrained text encoder is for.

## Run it on a Mac with Apple Silicon (M1 to M4)

```bash
git clone https://github.com/Charangp/cad-retrieve && cd cad-retrieve
bash scripts/setup_mac.sh                  # venv, PyTorch with Apple GPU support, this package, tests
source .venv/bin/activate
bash scripts/run_all.sh                    # generate, featurize, train, evaluate (pretrained backend)
```

Without internet, or for a quick check: `BACKEND=offline bash scripts/run_all.sh`.

### Search

```bash
python -m cadretrieve search --text "angle bracket with a triangular stiffening web"
python -m cadretrieve search --part my_bracket.stl
python -m cadretrieve serve                # REST API on http://127.0.0.1:8000/docs
```

```bash
curl "http://127.0.0.1:8000/search/text?q=disc%20with%20a%20bolt%20circle&k=5"
curl -F "file=@my_bracket.stl" "http://127.0.0.1:8000/search/part?k=5"
```

### Your own parts

```bash
python -m cadretrieve import --src path/to/library --data data_mine   # subfolder name = family (for evaluation only)
python -m cadretrieve featurize --data data_mine
```

STEP files are read when `pip install cadquery` is installed.

## Project structure

```
src/cadretrieve/
  parts.py      procedural part families, descriptions, mirrored / stretched variants
  geometry.py   loading (STL/OBJ/STEP), normalisation, point sampling, D2 baseline
  render.py     headless multi-view rendering (matplotlib, no OpenGL needed)
  encoders.py   DINOv2 / MiniLM (pretrained) or simple offline encoders, PointNet
  model.py      shared embedding, InfoNCE loss, augmentation, training loop
  metrics.py    Recall@k, Precision@k, AP / mAP, rank of a target
  pipeline.py   featurize, train, evaluate, search index
  api.py        FastAPI service, gallery.py result galleries, cli.py command line
tests/          25 unit tests (metrics, geometry, rendering, model, a tiny training run)
```

## Next steps

* Run on a real library (ABC subset) where families are not given and judge results by hand.
* Replace PointNet with a graph neural network on the **B-Rep face-adjacency graph** (faces as nodes, convex/concave
  edges), which keeps the exact topology that point clouds lose.
* Add dimension filters and a "why is this similar" view that highlights matching features.
* FAISS index for libraries with hundreds of thousands of parts.

## License

MIT
