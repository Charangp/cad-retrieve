"""Retrieval metrics. A result is relevant when it belongs to the same part family as the query."""
from __future__ import annotations

import numpy as np


def cosine_rank(queries: np.ndarray, index: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Indices of index items sorted by cosine similarity, best first. (Q, N)."""
    q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
    x = index / (np.linalg.norm(index, axis=1, keepdims=True) + 1e-8)
    sims = q @ x.T
    if exclude_self:
        np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1)


def recall_at_k(ranked_labels: np.ndarray, query_labels: np.ndarray, k: int) -> float:
    """Share of queries with at least one relevant result in the top k."""
    hits = (ranked_labels[:, :k] == query_labels[:, None]).any(axis=1)
    return float(hits.mean())


def precision_at_k(ranked_labels: np.ndarray, query_labels: np.ndarray, k: int) -> float:
    return float((ranked_labels[:, :k] == query_labels[:, None]).mean())


def average_precision(rel: np.ndarray) -> float:
    """AP for one query from a boolean relevance vector in rank order."""
    rel = np.asarray(rel, dtype=bool)
    if not rel.any():
        return 0.0
    hits = np.cumsum(rel)
    precisions = hits[rel] / (np.flatnonzero(rel) + 1)
    return float(precisions.mean())


def mean_average_precision(ranked_labels: np.ndarray, query_labels: np.ndarray) -> float:
    return float(np.mean([average_precision(r == q) for r, q in zip(ranked_labels, query_labels)]))


def rank_of(ranking: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1-based rank of a single target item per query (e.g. the mirrored copy of the query part)."""
    return np.array([int(np.flatnonzero(r == t)[0]) + 1 for r, t in zip(ranking, target)])
