"""Serving-layer tests.

The inference tests build a bundle in-memory from tiny fixtures so they run
without a trained model on disk. The API tests need a real bundle and skip when
`python scripts/train.py` hasn't been run.
"""

import numpy as np
import pandas as pd
import pytest

from recsys.artifacts import Bundle
from recsys.config import MODELS
from recsys.ranking.features import (
    assemble_features,
    build_item_features,
    build_user_features,
    build_user_genre_profile,
)
from recsys.serving.inference import RecommenderService


class FakeIdMap:
    def __init__(self, ids):
        self.id_to_idx = {i: n for n, i in enumerate(ids)}


class FakeALS:
    """Stands in for the fitted ALS model: known users get candidates, unknown
    users get nothing (which is what triggers the cold-start path)."""

    def __init__(self, known_users, candidates):
        self.user_map = FakeIdMap(known_users)
        self._candidates = candidates

    def recommend(self, user_id, n=200):
        if user_id not in self.user_map.id_to_idx:
            return []
        return self._candidates[:n]

    def score_pairs(self, user_id, item_ids):
        return np.linspace(0.9, 0.1, len(item_ids)).astype(np.float32)


class FakeRanker:
    """Scores rows so that the *last* candidate wins — proves the ranker's order
    is what comes back, not stage 1's."""

    feature_names: list[str] = []

    def predict(self, X):
        return np.arange(len(X), dtype=float)


def _bundle() -> Bundle:
    movies = pd.DataFrame(
        {
            "movieId": [10, 20, 30],
            "title": ["A (1999)", "B (2005)", "C (2012)"],
            "genres": ["Action|Comedy", "Comedy", "Drama"],
        }
    )
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3],
            "movieId": [10, 20, 10, 30, 20],
            "rating": [5.0, 4.0, 5.0, 4.0, 5.0],
        }
    )
    item_f = build_item_features(ratings, movies)
    user_f = build_user_features(ratings, ratings)
    profile = build_user_genre_profile(ratings, item_f)

    frame = pd.DataFrame({"userId": 1, "movieId": [10, 20, 30], "als_score": [0.9, 0.5, 0.1]})
    _, feature_cols = assemble_features(frame, user_f, item_f, profile)

    return Bundle(
        als=FakeALS(known_users=[1, 2], candidates=[10, 20, 30]),
        ranker=FakeRanker(),
        user_features=user_f,
        item_features=item_f,
        user_genre_profile=profile,
        movies=movies,
        popular_items=[20, 10, 30],
        feature_cols=feature_cols,
        metadata={"dataset": "fixture"},
    )


def test_recommend_returns_ranker_order_not_candidate_order():
    svc = RecommenderService(_bundle(), n_candidates=3)
    recs = svc.recommend(1, k=3, explain=False)
    # FakeRanker scores ascending, so the highest-scored item is the last candidate.
    assert [r.item_id for r in recs] == [30, 20, 10]
    assert recs[0].title == "C (2012)"


def test_cold_user_falls_back_to_popularity():
    svc = RecommenderService(_bundle(), n_candidates=3)
    assert not svc.knows_user(999)
    recs = svc.recommend(999, k=2, explain=False)
    assert [r.item_id for r in recs] == [20, 10]
    assert "popular" in recs[0].reasons[0]


def test_k_caps_the_result_size():
    svc = RecommenderService(_bundle(), n_candidates=3)
    assert len(svc.recommend(1, k=2, explain=False)) == 2


def test_feature_matrix_matches_training_column_order():
    bundle = _bundle()
    svc = RecommenderService(bundle, n_candidates=3)
    _, X = svc._feature_matrix(1, [10, 20, 30])
    assert list(X.columns) == bundle.feature_cols


def test_missing_feature_columns_are_filled_not_dropped():
    """A bundle whose feature list mentions a genre the live table lost must
    still score: the column is filled with 0, not silently misaligned."""
    bundle = _bundle()
    bundle.feature_cols = bundle.feature_cols + ["g_Western"]
    svc = RecommenderService(bundle, n_candidates=3)
    _, X = svc._feature_matrix(1, [10, 20, 30])
    assert list(X.columns) == bundle.feature_cols
    assert (X["g_Western"] == 0).all()


# --------------------------------------------------------------------------- #
# API tests — need a trained bundle on disk
# --------------------------------------------------------------------------- #
needs_model = pytest.mark.skipif(
    not (MODELS / "metadata.json").exists(),
    reason="no trained bundle; run python scripts/train.py",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from recsys.serving.app import app

    with TestClient(app) as c:
        yield c


@needs_model
def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


@needs_model
def test_recommend_endpoint(client):
    body = client.get("/recommend/1?k=5").json()
    assert body["user_id"] == 1
    assert body["cold_start"] is False
    assert len(body["items"]) == 5
    assert all(i["title"] for i in body["items"])
    scores = [i["score"] for i in body["items"]]
    assert scores == sorted(scores, reverse=True)


@needs_model
def test_recommend_rejects_out_of_range_k(client):
    assert client.get("/recommend/1?k=0").status_code == 422
    assert client.get("/recommend/1?k=500").status_code == 422


@needs_model
def test_metrics_endpoint_exposed(client):
    client.get("/recommend/1?k=1")
    assert "http_requests_total" in client.get("/metrics").text
