"""Tests for the user-item matrix builder + id maps (no heavy deps needed)."""

import pandas as pd

from recsys.data.matrix import IdMap, build_user_item_matrix


def _toy():
    return pd.DataFrame(
        {
            "userId": [1, 1, 2, 3, 3],
            "movieId": [10, 20, 10, 30, 10],
            "rating": [5.0, 4.0, 5.0, 4.0, 5.0],
        }
    )


def test_idmap_roundtrip():
    m = IdMap.from_ids([10, 20, 10, 30])
    assert len(m) == 3
    for raw in (10, 20, 30):
        assert m.idx_to_id[m.id_to_idx[raw]] == raw


def test_matrix_shape_and_counts():
    ui, users, items = build_user_item_matrix(_toy())
    assert ui.shape == (3, 3)          # 3 users, 3 items
    assert ui.nnz == 5                 # 5 interactions, all distinct pairs
    assert ui.sum() == 5.0             # default weight 1.0 each


def test_duplicate_pairs_collapse():
    df = pd.DataFrame({"userId": [1, 1], "movieId": [10, 10]})
    ui, _, _ = build_user_item_matrix(df)
    assert ui.nnz == 1
    assert ui.sum() == 2.0             # two interactions summed into one cell


def test_weighted_matrix():
    ui, _, _ = build_user_item_matrix(_toy(), weight_col="rating")
    assert ui.sum() == 23.0            # sum of ratings
