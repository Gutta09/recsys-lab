"""SHAP explanations for the ranker (Phase 4).

Turns the LambdaMART model from a black box into a recommender that can say *why*
it ranked an item where it did — both globally (which features drive rankings
overall) and locally (a plain-English reason for a single recommendation). The
local reasons feed straight into the serving API's `reason` field (Phase 5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Map raw feature names to human phrases used in the "why this rec" text.
_PHRASES = {
    "als_score": "similar users with your taste liked it",
    "genre_affinity": "it matches the genres you watch most",
    "item_pop": "it's a widely watched title",
    "item_mean_rating": "it's highly rated by other users",
    "item_year": "it's from an era you tend to watch",
    "user_activity": "based on your viewing history",
    "user_mean_rating": "it fits how you usually rate films",
}


def humanize(feature: str) -> str:
    if feature in _PHRASES:
        return _PHRASES[feature]
    if feature.startswith("g_"):
        return f"it's a {feature[2:]} film, which you enjoy"
    return feature


class RankerExplainer:
    """Wraps SHAP's TreeExplainer around a trained LambdaMartRanker."""

    def __init__(self, ranker):
        import shap  # lazy: only needed for explainability

        assert ranker.model is not None, "ranker must be fitted"
        self.ranker = ranker
        self.feature_names = ranker.feature_names
        self.explainer = shap.TreeExplainer(ranker.model)

    def shap_values(self, X) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(X))

    def global_importance(self, X) -> pd.Series:
        """Mean |SHAP| per feature across rows — the global driver ranking."""
        vals = self.shap_values(X)
        mean_abs = np.abs(vals).mean(axis=0)
        return pd.Series(mean_abs, index=self.feature_names).sort_values(ascending=False)

    def explain_row(self, x_row) -> pd.Series:
        """Signed SHAP contributions for a single candidate row (1-row frame)."""
        vals = self.shap_values(x_row).reshape(-1)
        return pd.Series(vals, index=self.feature_names).sort_values(key=np.abs, ascending=False)

    def reasons(self, x_row, top_k: int = 3) -> list[str]:
        """Plain-English reasons: the top positive SHAP contributors for this
        recommendation, de-duplicated into readable phrases."""
        contribs = self.explain_row(x_row)
        positive = contribs[contribs > 0]
        out: list[str] = []
        seen: set[str] = set()
        for feature in positive.index:
            phrase = humanize(feature)
            if phrase not in seen:
                out.append(phrase)
                seen.add(phrase)
            if len(out) >= top_k:
                break
        return out
