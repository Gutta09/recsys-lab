"""Two-stage inference: ALS candidates -> LambdaMART ranking -> SHAP reasons.

This is the read path that the FastAPI layer wraps. It is deliberately free of
web-framework imports so it can be exercised directly in tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.artifacts import Bundle
from recsys.ranking.features import assemble_features


@dataclass
class RankedItem:
    item_id: int
    title: str | None
    score: float
    reasons: list[str]


class RecommenderService:
    """Holds the loaded bundle and answers recommendation queries.

    The SHAP explainer is built lazily: constructing it costs a second or two,
    which we don't want on the container's readiness path.
    """

    def __init__(self, bundle: Bundle, n_candidates: int = 200):
        self.bundle = bundle
        self.n_candidates = n_candidates
        self._explainer = None
        self._titles = (
            bundle.movies.set_index("movieId")["title"].to_dict()
            if "movieId" in bundle.movies.columns
            else {}
        )

    @classmethod
    def from_disk(cls, path=None, n_candidates: int = 200) -> "RecommenderService":
        return cls(Bundle.load(path), n_candidates=n_candidates)

    @property
    def explainer(self):
        if self._explainer is None:
            from recsys.ranking.explain import RankerExplainer

            self._explainer = RankerExplainer(self.bundle.ranker)
        return self._explainer

    def knows_user(self, user_id: int) -> bool:
        return user_id in self.bundle.als.user_map.id_to_idx

    def _feature_matrix(self, user_id: int, candidates: list) -> pd.DataFrame:
        als_score = self.bundle.als.score_pairs(user_id, candidates)
        frame = pd.DataFrame(
            {"userId": user_id, "movieId": candidates, "als_score": als_score}
        )
        assembled, _ = assemble_features(
            frame,
            self.bundle.user_features,
            self.bundle.item_features,
            self.bundle.user_genre_profile,
        )
        # Reindex to the exact training-time column order: a feature table
        # rebuilt on newer data can gain or lose genre columns, and LightGBM
        # silently mis-scores if the positions shift.
        X = assembled.reindex(columns=self.bundle.feature_cols, fill_value=0.0)
        return assembled, X.astype("float64")

    def recommend(self, user_id: int, k: int = 10, explain: bool = True) -> list[RankedItem]:
        candidates = self.bundle.als.recommend(user_id, n=self.n_candidates)

        if not candidates:
            # Cold user: stage 1 has no factors for them, so fall back to the
            # popularity baseline rather than returning nothing.
            return [
                RankedItem(
                    item_id=int(i),
                    title=self._titles.get(i),
                    score=0.0,
                    reasons=["it's popular right now (we don't know your taste yet)"],
                )
                for i in self.bundle.popular_items[:k]
            ]

        assembled, X = self._feature_matrix(user_id, candidates)
        scores = self.bundle.ranker.predict(X)
        top = np.argsort(scores)[::-1][:k]

        out: list[RankedItem] = []
        for row in top:
            item_id = int(assembled.iloc[row]["movieId"])
            reasons: list[str] = []
            if explain:
                reasons = self.explainer.reasons(X.iloc[[row]])
            out.append(
                RankedItem(
                    item_id=item_id,
                    title=self._titles.get(item_id),
                    score=float(scores[row]),
                    reasons=reasons,
                )
            )
        return out
