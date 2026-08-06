"""Feature-ablation study for the ranker (Phase 4).

Drop one feature *group* at a time, retrain the ranker, and measure the hit to
NDCG@K. This answers "which features actually matter?" — a question examiners and
ML interviewers reliably ask, and it's stronger evidence than importances alone.
"""

from __future__ import annotations

import pandas as pd

from recsys.eval import evaluate_ranking

from .features import recommend_from_scores
from .ranker import LambdaMartRanker

# How raw feature columns roll up into interpretable groups.
GROUP_RULES = {
    "als": lambda c: c == "als_score",
    "genre_affinity": lambda c: c == "genre_affinity",
    "item_meta": lambda c: c in {"item_pop", "item_mean_rating", "item_year"},
    "item_genres": lambda c: c.startswith("g_"),
    "user": lambda c: c.startswith("user_"),
}


def group_features(feature_cols) -> dict[str, list[str]]:
    """Map feature columns into named groups. Columns matching no rule are
    collected under 'other' so nothing is silently lost."""
    groups: dict[str, list[str]] = {name: [] for name in GROUP_RULES}
    groups["other"] = []
    for c in feature_cols:
        for name, rule in GROUP_RULES.items():
            if rule(c):
                groups[name].append(c)
                break
        else:
            groups["other"].append(c)
    return {name: cols for name, cols in groups.items() if cols}


def run_feature_ablation(
    X_tr,
    y_tr,
    g_tr,
    X_va,
    y_va,
    g_va,
    eval_frame: pd.DataFrame,
    feature_cols: list[str],
    ground_truth: dict,
    ranker_kwargs: dict | None = None,
    ks=(10,),
    k_recommend: int = 20,
) -> pd.DataFrame:
    """Retrain the ranker with each feature group removed and report metrics.

    `eval_frame` is the assembled eval features (must still contain userId/movieId
    so recommendations can be reconstructed). Returns a DataFrame indexed by
    'full' and '-<group>' rows, with a `ndcg@K_delta` column vs the full model.
    """
    ranker_kwargs = ranker_kwargs or {}

    def fit_and_score(cols: list[str]) -> dict:
        ranker = LambdaMartRanker(**ranker_kwargs).fit(
            X_tr[cols], y_tr, g_tr, X_va[cols], y_va, g_va
        )
        scores = ranker.predict(eval_frame[cols])
        recs = recommend_from_scores(eval_frame, scores, k=k_recommend)
        return evaluate_ranking(recs, ground_truth, ks=ks)

    groups = group_features(feature_cols)
    rows = {"full": fit_and_score(feature_cols)}
    for name, cols in groups.items():
        remaining = [c for c in feature_cols if c not in cols]
        if not remaining:
            continue
        rows[f"-{name}"] = fit_and_score(remaining)

    table = pd.DataFrame(rows).T
    primary = f"ndcg@{ks[0]}"
    if primary in table.columns:
        table[f"{primary}_delta"] = table[primary] - table.loc["full", primary]
    return table
