"""Build the user-item sparse matrix + id<->index mappings that ALS needs.

Recommenders work on integer matrix indices, but our data uses raw userId/movieId.
`IdMap` keeps the translation in both directions so we can go from model output
back to real item ids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@dataclass
class IdMap:
    """Bidirectional mapping between raw ids and contiguous 0..N-1 indices."""

    id_to_idx: dict
    idx_to_id: np.ndarray  # idx_to_id[i] = raw id for index i

    @classmethod
    def from_ids(cls, ids) -> "IdMap":
        unique = pd.unique(pd.Series(ids))
        id_to_idx = {rid: i for i, rid in enumerate(unique)}
        idx_to_id = np.asarray(unique)
        return cls(id_to_idx=id_to_idx, idx_to_id=idx_to_id)

    def __len__(self) -> int:
        return len(self.idx_to_id)


def build_user_item_matrix(
    interactions: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "movieId",
    weight_col: str | None = None,
) -> tuple[csr_matrix, IdMap, IdMap]:
    """Return (user_items CSR [n_users x n_items], user_map, item_map).

    If `weight_col` is None, every observed interaction gets weight 1.0 (pure
    implicit feedback). Pass e.g. "rating" to weight by confidence.
    """
    user_map = IdMap.from_ids(interactions[user_col])
    item_map = IdMap.from_ids(interactions[item_col])

    rows = interactions[user_col].map(user_map.id_to_idx).to_numpy()
    cols = interactions[item_col].map(item_map.id_to_idx).to_numpy()
    if weight_col is None:
        data = np.ones(len(interactions), dtype=np.float32)
    else:
        data = interactions[weight_col].to_numpy(dtype=np.float32)

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_map), len(item_map)),
        dtype=np.float32,
    )
    # Collapse any duplicate (user, item) pairs into a single summed entry.
    matrix.sum_duplicates()
    return matrix, user_map, item_map
