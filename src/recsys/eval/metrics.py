"""Ranking metrics for top-K recommendation.

These are the metrics recsys teams actually report. Getting them right (and
reporting NDCG/Recall@K instead of rating RMSE) is a strong signal in interviews.

Conventions
-----------
- `recommended`: list/array of item ids in ranked order (best first).
- `relevant`: set/collection of ground-truth relevant item ids for that user.
- All *_at_k functions operate on a single user; `evaluate_ranking` aggregates
  across users.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    if k <= 0:
        return 0.0
    rel = set(relevant)
    top_k = list(recommended)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in rel)
    return hits / k


def recall_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    top_k = list(recommended)[:k]
    hits = sum(1 for item in top_k if item in rel)
    return hits / len(rel)


def average_precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    """AP@K — precision averaged over the positions where a hit occurs."""
    rel = set(relevant)
    if not rel:
        return 0.0
    top_k = list(recommended)[:k]
    score = 0.0
    hits = 0
    for i, item in enumerate(top_k, start=1):
        if item in rel:
            hits += 1
            score += hits / i
    return score / min(len(rel), k)


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    gains = np.asarray(gains, dtype=float)[:k]
    if gains.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, gains.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    """Binary-relevance NDCG@K. Extend `gains` for graded relevance."""
    rel = set(relevant)
    if not rel:
        return 0.0
    top_k = list(recommended)[:k]
    gains = [1.0 if item in rel else 0.0 for item in top_k]
    dcg = dcg_at_k(gains, k)
    ideal_gains = [1.0] * min(len(rel), k)
    idcg = dcg_at_k(ideal_gains, k)
    return dcg / idcg if idcg > 0 else 0.0


def coverage(all_recommended: Iterable[Sequence], catalog_size: int) -> float:
    """Catalog coverage: fraction of the item catalog that ever gets recommended.
    A model that only ever recommends blockbusters has low coverage."""
    if catalog_size <= 0:
        return 0.0
    seen: set = set()
    for recs in all_recommended:
        seen.update(recs)
    return len(seen) / catalog_size


def evaluate_ranking(
    recommendations: dict,
    ground_truth: dict,
    ks: Sequence[int] = (5, 10, 20),
    catalog_size: int | None = None,
) -> dict:
    """Aggregate metrics across users.

    Parameters
    ----------
    recommendations : {user_id: [ranked item ids]}
    ground_truth    : {user_id: {relevant item ids}}
    ks              : cutoffs to report
    catalog_size    : if given, also report coverage
    """
    users = [u for u in ground_truth if ground_truth[u]]
    results: dict = {}
    for k in ks:
        precisions, recalls, ndcgs, maps = [], [], [], []
        for u in users:
            recs = recommendations.get(u, [])
            rel = ground_truth[u]
            precisions.append(precision_at_k(recs, rel, k))
            recalls.append(recall_at_k(recs, rel, k))
            ndcgs.append(ndcg_at_k(recs, rel, k))
            maps.append(average_precision_at_k(recs, rel, k))
        results[f"precision@{k}"] = float(np.mean(precisions)) if precisions else 0.0
        results[f"recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        results[f"ndcg@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0
        results[f"map@{k}"] = float(np.mean(maps)) if maps else 0.0

    if catalog_size:
        results["coverage"] = coverage(recommendations.values(), catalog_size)
    return results
