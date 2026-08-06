"""Stage 2: LightGBM LambdaMART learning-to-rank — the model you 'train your own'.

This is the centerpiece of the project. LightGBM's `lambdarank` objective
optimizes NDCG directly: it learns to re-order the ALS candidates so true
positives rise to the top.

    ranker = LambdaMartRanker().fit(X, y, group, X_val, y_val, group_val)
    scores = ranker.predict(X_test)          # higher = more relevant
"""

from __future__ import annotations

import numpy as np


class LambdaMartRanker:
    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        eval_at: tuple[int, ...] = (5, 10, 20),
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.eval_at = list(eval_at)
        self.random_state = random_state

        self.model = None
        self.feature_names: list[str] = []

    def fit(
        self,
        X,
        y,
        group,
        X_val=None,
        y_val=None,
        group_val=None,
        early_stopping_rounds: int = 50,
    ) -> "LambdaMartRanker":
        # Lazy import so the package works without lightgbm installed.
        import lightgbm as lgb

        self.feature_names = list(X.columns) if hasattr(X, "columns") else []

        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            importance_type="gain",
        )

        fit_kwargs: dict = {"group": group, "eval_at": self.eval_at}
        if X_val is not None and group_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_group"] = [group_val]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ]

        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        assert self.model is not None, "call fit() first"
        return self.model.predict(X)

    def rank(self, X, item_ids, n: int = 10) -> list:
        """Score candidate rows for one user and return the top-n item ids."""
        scores = self.predict(X)
        order = np.argsort(scores)[::-1][:n]
        return [item_ids[i] for i in order]

    def feature_importance(self) -> dict:
        """{feature: gain importance}, sorted high to low — useful for the report
        and as a lightweight sanity check before you bring in SHAP (Phase 4)."""
        assert self.model is not None, "call fit() first"
        importances = self.model.feature_importances_
        names = self.feature_names or [f"f{i}" for i in range(len(importances))]
        pairs = sorted(zip(names, importances), key=lambda kv: kv[1], reverse=True)
        return dict(pairs)
