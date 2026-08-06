"""Stage 1 candidate generation: ALS collaborative filtering (implicit feedback).

Wraps the `implicit` library's C-backed AlternatingLeastSquares and speaks in
*raw ids* (userId / movieId) at its boundary, so it's a drop-in swap for
PopularityRecommender in evaluation.

    from recsys.data.matrix import build_user_item_matrix
    ui, user_map, item_map = build_user_item_matrix(train)
    als = ALSRecommender().fit(ui, user_map, item_map)
    als.recommend(user_id=1, n=200)          # -> list of raw movieIds
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from recsys.data.matrix import IdMap


class ALSRecommender:
    def __init__(
        self,
        factors: int = 128,
        regularization: float = 0.05,
        iterations: int = 20,
        random_state: int = 42,
    ):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state

        self.model = None
        self.user_items: csr_matrix | None = None
        self.user_map: IdMap | None = None
        self.item_map: IdMap | None = None

    def fit(self, user_items: csr_matrix, user_map: IdMap, item_map: IdMap) -> "ALSRecommender":
        # Imported lazily so the rest of the package works without `implicit` installed.
        from implicit.als import AlternatingLeastSquares

        self.user_items = user_items.tocsr()
        self.user_map = user_map
        self.item_map = item_map

        self.model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
        self.model.fit(self.user_items)
        return self

    def recommend(self, user_id, n: int = 200, exclude_seen: bool = True) -> list:
        """Top-n raw item ids for a raw user id. Unknown users -> []."""
        assert self.model is not None, "call fit() first"
        u_idx = self.user_map.id_to_idx.get(user_id)
        if u_idx is None:
            return []  # cold user — stage 1 can't help; fall back to popularity upstream

        ids, _scores = self.model.recommend(
            u_idx,
            self.user_items[u_idx],
            N=n,
            filter_already_liked_items=exclude_seen,
        )
        return [self.item_map.idx_to_id[i] for i in ids]

    def score_pairs(self, user_id, item_ids) -> np.ndarray:
        """ALS dot-product score for specific (user, item) pairs.

        This is the feature the Stage-2 ranker consumes (`als_score`). Items the
        model never saw get score 0.0.
        """
        assert self.model is not None, "call fit() first"
        u_idx = self.user_map.id_to_idx.get(user_id)
        if u_idx is None:
            return np.zeros(len(item_ids), dtype=np.float32)

        u_vec = self.model.user_factors[u_idx]
        scores = np.zeros(len(item_ids), dtype=np.float32)
        for j, raw_item in enumerate(item_ids):
            i_idx = self.item_map.id_to_idx.get(raw_item)
            if i_idx is not None:
                scores[j] = float(u_vec @ self.model.item_factors[i_idx])
        return scores

    def recommend_all(self, user_ids, n: int = 200) -> dict:
        """Convenience: {user_id: [item ids]} for a batch of users."""
        return {u: self.recommend(u, n=n) for u in user_ids}
