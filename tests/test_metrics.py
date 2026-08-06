"""Unit tests for ranking metrics. Run: pytest"""

from recsys.eval.metrics import (
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k():
    recs = [1, 2, 3, 4]
    rel = {2, 4}
    assert precision_at_k(recs, rel, 4) == 0.5
    assert precision_at_k(recs, rel, 2) == 0.5  # item 2 hits


def test_recall_at_k():
    recs = [1, 2, 3, 4]
    rel = {2, 4, 9}  # 9 is not recommended
    assert recall_at_k(recs, rel, 4) == 2 / 3


def test_ndcg_perfect_ranking_is_one():
    recs = [10, 20, 30]
    rel = {10, 20, 30}
    assert ndcg_at_k(recs, rel, 3) == 1.0


def test_ndcg_rewards_higher_positions():
    rel = {1}
    top = ndcg_at_k([1, 2, 3], rel, 3)
    bottom = ndcg_at_k([2, 3, 1], rel, 3)
    assert top > bottom


def test_average_precision():
    # relevant at ranks 1 and 3 -> AP = (1/1 + 2/3) / 2
    recs = [1, 9, 2, 8]
    rel = {1, 2}
    assert abs(average_precision_at_k(recs, rel, 4) - ((1 + 2 / 3) / 2)) < 1e-9


def test_empty_relevant_is_zero():
    assert precision_at_k([1, 2], set(), 2) == 0.0
    assert recall_at_k([1, 2], set(), 2) == 0.0
    assert ndcg_at_k([1, 2], set(), 2) == 0.0
