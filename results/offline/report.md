Backend: `offline`, 90 held-out test parts.

**Part -> part search** (relevant = same part family)

| Representation | Recall@1 | Precision@5 | mAP |
|---|---|---|---|
| D2 shape histogram (no learning) | 0.69 | 0.56 | 0.49 |
| Rendered views, frozen image encoder | 0.74 | 0.63 | 0.64 |
| Geometry (trained PointNet) | 0.99 | 0.93 | 0.91 |
| Views (trained projection) | 0.93 | 0.81 | 0.79 |
| Geometry + views (fused) | 0.98 | 0.91 | 0.87 |

**Find the same part after it was mirrored or stretched** (rank of the original)

| Representation | Mirror: top-1 | Mirror: median rank | Stretch: top-1 | Stretch: median rank |
|---|---|---|---|---|
| D2 shape histogram (no learning) | 0.86 | 1 | 0.34 | 3 |
| Rendered views, frozen image encoder | 0.80 | 1 | 0.51 | 1 |
| Geometry (trained PointNet) | 0.84 | 1 | 0.59 | 1 |
| Geometry + views (fused) | 0.84 | 1 | 0.58 | 1 |

**Text -> part search** with phrasings never seen in training

Learned shared space (text searched against geometry + views only): precision@5 0.47, mAP 0.52. Matching against the parts' own descriptions: mAP 0.42.
