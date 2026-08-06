"""Popularity baseline — the number every other model must beat.

Always ship a baseline first. If your fancy ALS/LambdaMART can't beat
"just recommend the most popular items," something is wrong.
"""

from __future__ import annotations

import pandas as pd


class PopularityRecommender:
    def __init__(self) -> None:
        self._ranked_items: list = []

    def fit(self, train: pd.DataFrame, item_col: str = "movieId") -> "PopularityRecommender":
        counts = train[item_col].value_counts()
        self._ranked_items = counts.index.tolist()
        return self

    def recommend(self, user_id=None, n: int = 10, exclude: set | None = None) -> list:
        exclude = exclude or set()
        recs = [i for i in self._ranked_items if i not in exclude]
        return recs[:n]
