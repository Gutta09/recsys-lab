"""Tests for ranker feature engineering. No lightgbm/implicit needed —
we use a tiny fake recommender to exercise candidate assembly."""

import numpy as np
import pandas as pd

from recsys.ranking import (
    assemble_features,
    build_candidate_frame,
    build_item_features,
    build_user_features,
    build_user_genre_profile,
    group_sizes,
    recommend_from_scores,
)


def _movies():
    return pd.DataFrame(
        {
            "movieId": [10, 20, 30],
            "title": ["A (1999)", "B (2005)", "C (2012)"],
            "genres": ["Action|Comedy", "Comedy", "Drama"],
        }
    )


def _ratings():
    return pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3],
            "movieId": [10, 20, 10, 30, 20],
            "rating": [5.0, 4.0, 5.0, 4.0, 5.0],
        }
    )


class FakeRecommender:
    """Returns fixed candidates and deterministic scores."""

    def recommend(self, user_id, n=200):
        return [10, 20, 30][:n]

    def score_pairs(self, user_id, item_ids):
        return np.array([0.9, 0.5, 0.1][: len(item_ids)], dtype=np.float32)


def test_item_features_have_genre_multihot_and_year():
    feats = build_item_features(_ratings(), _movies())
    assert "g_Comedy" in feats.columns
    assert feats.loc[10, "g_Action"] == 1
    assert feats.loc[10, "g_Comedy"] == 1
    assert feats.loc[30, "g_Drama"] == 1
    assert feats.loc[10, "item_year"] == 1999
    assert feats.loc[10, "item_pop"] == 2  # rated by users 1 and 2


def test_user_features():
    pos = _ratings()
    uf = build_user_features(pos, _ratings())
    assert uf.loc[1, "user_activity"] == 2
    assert uf.loc[2, "user_activity"] == 2


def test_candidate_frame_labels_and_drops_no_signal_users():
    # user 1 liked {10,20}; user 99 liked nothing in the candidate set -> dropped
    positive_lookup = {1: {20}, 99: {999}}
    frame = build_candidate_frame(FakeRecommender(), [1, 99], positive_lookup, n_candidates=3)
    assert set(frame["userId"].unique()) == {1}
    # label is 1 exactly on movie 20
    assert frame.loc[frame["movieId"] == 20, "label"].iloc[0] == 1
    assert frame.loc[frame["movieId"] == 10, "label"].iloc[0] == 0


def test_assemble_features_and_group_sizes():
    ratings, movies = _ratings(), _movies()
    item_f = build_item_features(ratings, movies)
    user_f = build_user_features(ratings, ratings)
    profile = build_user_genre_profile(ratings, item_f)

    positive_lookup = {1: {20}, 2: {30}}
    frame = build_candidate_frame(FakeRecommender(), [1, 2], positive_lookup, n_candidates=3)
    X, cols = assemble_features(frame, user_f, item_f, profile)

    assert "als_score" in cols and "genre_affinity" in cols
    assert "label" not in cols and "userId" not in cols
    # sorted by user, so group sizes align; 2 users * 3 candidates
    assert group_sizes(X).tolist() == [3, 3]
    assert X["genre_affinity"].notna().all()


def test_recommend_from_scores_orders_by_score():
    frame = pd.DataFrame({"userId": [1, 1, 1], "movieId": [10, 20, 30]})
    scores = np.array([0.1, 0.9, 0.5])
    recs = recommend_from_scores(frame, scores, k=2)
    assert recs[1] == [20, 30]
