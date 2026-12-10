# CADRetrieve: Multimodal Retrieval of Similar CAD Parts

**Garikapati Sai Charan** · M.Sc. Artificial Intelligence, Brandenburg University of Technology (BTU) Cottbus-Senftenberg
Independent project, 2026

<p align="center"><img src="results/pretrained/gallery_part_search.png" width="720"><br>
<em>Figure 1. Part-to-part retrieval on held-out test parts with frozen DINOv2 view features. Left: query part.
Right: top 5 retrieved parts (green = same part family, red = different family).</em></p>

## 1. Motivation

In mechanical engineering, a new part is often designed although an almost identical part already exists in the
company's PDM system. Each duplicate creates extra drawings, supplier quotes and inventory items. Searching by file name
rarely helps, because part names are inconsistent. A better search would look at **what the part is**: its 3D geometry,
how it looks, and how engineers describe it.

I wanted to understand which representation of a CAD part is actually useful for this, and whether combining several of
them helps. This project is my attempt to answer that on a small, controlled dataset before moving to real CAD data.

## 2. Research questions

1. **RQ1.** How well do different representations of a part (classic shape descriptor, rendered views, learned
   geometry) retrieve parts of the same family?
2. **RQ2.** Does contrastive alignment of geometry, views and text into one shared space improve retrieval?
3. **RQ3.** How robust are the representations to mirroring and non-uniform scaling, which do not change what an
   engineer would call "the same kind of part"?
4. **RQ4.** Can parts be found from a free-text description written in different words than the stored metadata?

## 3. Related work

* **Shape descriptors.** The D2 shape distribution (Osada et al., 2002) describes a shape by the histogram of distances
  between random surface points. It needs no training and is used here as the classic baseline.
* **Learning on point clouds.** PointNet (Qi et al., 2017) learns directly from unordered point sets with a shared
  per-point MLP and max pooling.
* **Multi-view representations.** Multi-view CNNs (Su et al., 2015) showed that rendering a 3D shape from several
  viewpoints and using image features works surprisingly well for 3D retrieval. DINOv2 (Oquab et al., 2023) is a strong
  self-supervised image encoder that I use frozen.
* **Contrastive multimodal learning.** CLIP (Radford et al., 2021) aligns images and text with a symmetric InfoNCE loss.
  ULIP (Xue et al., 2023) extends this idea to 3D point clouds, images and text, which is close to what I do here at a
  much smaller scale.
* **CAD datasets.** The ABC dataset (Koch et al., 2019) and the Fusion 360 Gallery (Willis et al., 2021) provide real
  CAD models, but no clean "same family" labels, which makes quantitative retrieval evaluation hard.

## 4. Method

### 4.1 Dataset

Because real CAD datasets lack ground-truth similarity labels, I wrote a **procedural generator** with 9 part families
that mimic a mechanical part library: flat plates, L-brackets, gusseted brackets (deliberately close to L-brackets),
U-channels, round flanges, stepped shafts, bushings, slotted blocks and hex standoffs. Each part has random dimensions,
hole counts and features, a watertight mesh (built with `trimesh` and `manifold3d` boolean operations) and a short
engineering description, for example *"angle bracket with 3 holes, legs 62 and 41 mm, 35 mm wide"*.

* 360 parts (40 per family), split per family into 270 training and 90 test parts.
* For every test part, a **mirrored** copy and a **non-uniformly stretched** copy (0.8 to 1.25 per axis) are created.
* 9 extra text queries, one per family, written with **different words** than any training description
  (e.g. *"corner bracket bent at a right angle for wall mounting"*).

### 4.2 Representations

| Modality | Input | Encoder |
|---|---|---|
| Geometry | 1,024 surface points with normals | PointNet, trained from scratch |
| Rendered views | 6 shaded views (4 isometric, top, front), 160 x 160 px | DINOv2-small, frozen (CLS token, averaged over views) |
| Text | part description | all-MiniLM-L6-v2, frozen |
| Baseline | 20,000 random point pairs | D2 distance histogram, no learning |

All parts are centred and scaled to the unit sphere first, so retrieval does not depend on units or position.

### 4.3 Contrastive alignment

Small projection heads map the view and text features into a 256-dimensional space, and the PointNet outputs directly
into the same space. The three embeddings of the same part are trained to be close with a symmetric InfoNCE loss over
all three pairs (geometry-views, geometry-text, views-text) and a learnable temperature, as in CLIP. The image and text
encoders stay frozen. Point clouds are augmented with random rotation about the vertical axis, random mirroring and
non-uniform scaling. Training: 80 epochs, batch size 64, AdamW, learning rate 1e-3 with cosine decay.

Family labels are **never** used during training. They are only used for evaluation.

### 4.4 Evaluation

* **Part to part:** every test part is a query against the other test parts. Relevant = same family.
  Metrics: Recall@1, Precision@5, mean average precision (mAP).
* **Invariance:** the mirrored or stretched copy is the query; I report how often the original is ranked first.
* **Text to part:** the 9 unseen text queries are searched against the test parts.

## 5. Results

All results below are from a MacBook with Apple Silicon (`results/pretrained/report.md`).

**Table 1. Part-to-part retrieval (RQ1, RQ2).**

| Representation | Recall@1 | Precision@5 | mAP |
|---|---|---|---|
| D2 shape histogram (no learning) | 0.69 | 0.56 | 0.49 |
| **Rendered views, frozen DINOv2** | **0.99** | **0.98** | **0.93** |
| Geometry (trained PointNet) | 0.98 | 0.90 | 0.84 |
| Views (trained projection) | 0.94 | 0.81 | 0.73 |
| Geometry + views (fused) | 0.96 | 0.88 | 0.80 |

**Table 2. Robustness: share of queries where the original part is ranked first (RQ3).**

| Representation | Mirrored copy | Stretched copy |
|---|---|---|
| D2 shape histogram | 0.86 | 0.34 |
| Rendered views, frozen DINOv2 | 0.99 | 0.77 |
| Geometry (trained PointNet) | 0.86 | 0.64 |
| Geometry + views (fused) | 0.98 | 0.73 |

**Table 3. Text-to-part retrieval with unseen phrasings (RQ4).**

| Method | mAP |
|---|---|
| Text in the learned shared space, searched against geometry + views | 0.46 |
| Text matched against the stored part descriptions (MiniLM only) | 0.66 |

**Ablation without pretrained encoders** (`results/offline/report.md`): when DINOv2 and MiniLM are replaced with simple
image statistics and hashed words, the trained PointNet reaches mAP 0.91 while the simple image features reach only 0.64.

## 6. Discussion

* **RQ1: a strong pretrained image model is hard to beat.** Frozen DINOv2 features of six rendered views give the best
  retrieval (mAP 0.93) without any training. This agrees with earlier multi-view work: rendering a part the way a CAD
  viewer shows it is a very good representation.
* **RQ1: learned geometry helps most when image features are weak.** In the ablation, the PointNet lifts mAP from 0.49
  (D2) to 0.91 with only 270 unlabelled training parts.
* **RQ2: on this small dataset, alignment hurt.** Projecting DINOv2 features into the shared space lowers mAP from 0.93
  to 0.73, and fusing with geometry does not recover it. My interpretation is that with 270 parts, forcing three
  modalities into one space loses information that the frozen features already had. I expect this to change with much
  more data, or by training only a light adapter while keeping the frozen features.
* **RQ3: mirroring is easy, stretching is hard.** Mirrored copies are found almost always, stretched copies less often,
  because a stretched part also resembles its larger siblings. For real part reuse, dimensions should probably be a
  filter on top of the embedding rather than part of it.
* **RQ4: text alignment needs more data.** Searching with text in the shared space (0.46) is worse than matching the
  stored descriptions directly (0.66). With only one description per part, the text projection overfits.
* **Failure cases** are the ones engineers would also argue about: bushings vs hex standoffs (both short tubes with a
  bore) and L-brackets vs gusseted brackets (one thin rib is the only difference).

## 7. Limitations

* The dataset is synthetic with 9 clean families. Real part libraries are messier, and "similar" is often subjective.
* Descriptions are generated from templates, so the text modality is easier than real engineering metadata.
* Results come from a single training run; I did not average over several seeds.
* PointNet ignores the exact B-Rep topology (faces, edges) that real CAD models have.

## 8. Future work

* Evaluate on a subset of the ABC dataset, with relevance judged by hand for a sample of queries.
* Replace PointNet with a graph neural network on the B-Rep face-adjacency graph (faces as nodes, convex and concave
  edges), which keeps the exact topology.
* Keep the frozen DINOv2 features and learn only a light adapter; repeat with several seeds.
* Add dimension filters and a FAISS index for libraries with hundreds of thousands of parts.

## 9. Reproducing the results

Tested on a MacBook with Apple Silicon (M-series, Apple GPU via MPS); also runs on Linux and on CPU.

```bash
git clone https://github.com/Charangp/cad-retrieve && cd cad-retrieve
bash scripts/setup_mac.sh                  # virtual environment, dependencies, 25 unit tests
source .venv/bin/activate
bash scripts/run_all.sh                    # generate data, extract features, train, evaluate (about 15 min)
```

Without internet (no pretrained models): `BACKEND=offline bash scripts/run_all.sh`.

Search with the trained model:

```bash
python -m cadretrieve search --text "angle bracket with a triangular stiffening web"
python -m cadretrieve search --part my_bracket.stl
python -m cadretrieve serve                # small REST API, docs at http://127.0.0.1:8000/docs
```

Own parts (STL, OBJ, PLY, or STEP with `pip install cadquery`):

```bash
python -m cadretrieve import --src path/to/library --data data_mine   # subfolder name = family label
```

### Code structure

```
src/cadretrieve/
  parts.py      procedural part families, descriptions, mirrored and stretched variants
  geometry.py   mesh loading, normalisation, point sampling, D2 descriptor
  render.py     multi-view rendering without OpenGL (matplotlib)
  encoders.py   DINOv2 and MiniLM encoders, offline fallbacks, PointNet
  model.py      shared embedding, InfoNCE loss, augmentation, training loop
  metrics.py    Recall@k, Precision@k, average precision
  pipeline.py   feature extraction, training, evaluation, search index
  cli.py, api.py, gallery.py
tests/          25 unit tests
results/        reports and figures (pretrained and offline)
```

## References

1. R. Osada, T. Funkhouser, B. Chazelle, D. Dobkin. *Shape Distributions.* ACM Transactions on Graphics, 2002.
2. C. R. Qi, H. Su, K. Mo, L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation.* CVPR 2017.
3. H. Su, S. Maji, E. Kalogerakis, E. Learned-Miller. *Multi-view Convolutional Neural Networks for 3D Shape Recognition.* ICCV 2015.
4. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
5. A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021.
6. L. Xue et al. *ULIP: Learning a Unified Representation of Language, Images, and Point Clouds for 3D Understanding.* CVPR 2023.
7. S. Koch et al. *ABC: A Big CAD Model Dataset for Geometric Deep Learning.* CVPR 2019.
8. K. D. D. Willis et al. *Fusion 360 Gallery: A Dataset and Environment for Programmatic CAD Construction from Human Design Sequences.* SIGGRAPH 2021.
9. N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.

## License

MIT
