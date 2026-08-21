"""Feature engineering for the stage-2 ranker (Weeks 5-7).

The ranker sees one row per (user, candidate item) pair and learns to order the
candidates ALS handed it. The quality of *these* features is what separates a
mediocre NDCG from a strong one — this is the craft part of the project.

Feature groups built here:
  user   : activity count, mean rating
  item   : popularity, mean rating, release year, genre multi-hot
  cross  : als_score (from stage 1), genre_affinity (user taste . item genres)

Everything speaks in raw userId / movieId so it lines up with the rest of the
pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GENRE_PREFIX = "g_"


# --------------------------------------------------------------------------- #
# Item-side features
# --------------------------------------------------------------------------- #
def _genre_multihot(movies: pd.DataFrame) -> pd.DataFrame:
    """movies['genres'] like 'Action|Comedy' -> multi-hot columns g_Action, ..."""
    genres = movies["genres"].fillna("").str.get_dummies(sep="|")
    genres.columns = [f"{GENRE_PREFIX}{c}" for c in genres.columns]
    genres.index = pd.Index(movies["movieId"].to_numpy(), name="movieId")
    # Drop MovieLens' "(no genres listed)" placeholder column if present.
    drop = [c for c in genres.columns if "no genres listed" in c.lower()]
    return genres.drop(columns=drop, errors="ignore")


def build_item_features(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Per-item features indexed by movieId."""
    pop = ratings.groupby("movieId").size().rename("item_pop")
    mean_r = ratings.groupby("movieId")["rating"].mean().rename("item_mean_rating")

    m = movies.set_index("movieId")
    year = (
        m["title"].str.extract(r"\((\d{4})\)", expand=False).astype("float")
    ).rename("item_year")

    genres = _genre_multihot(movies)

    feats = pd.concat([pop, mean_r, year], axis=1).join(genres, how="outer")
    feats["item_pop"] = feats["item_pop"].fillna(0)
    feats["item_mean_rating"] = feats["item_mean_rating"].fillna(feats["item_mean_rating"].mean())
    feats["item_year"] = feats["item_year"].fillna(feats["item_year"].median())
    genre_cols = [c for c in feats.columns if c.startswith(GENRE_PREFIX)]
    feats[genre_cols] = feats[genre_cols].fillna(0)
    # An outer join over differing indexes drops the name, which silently breaks
    # the downstream merge on "movieId".
    feats.index.name = "movieId"
    return feats


# --------------------------------------------------------------------------- #
# User-side features
# --------------------------------------------------------------------------- #
def build_user_features(positives: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Per-user features indexed by userId. `positives` is the implicit
    interaction table; `ratings` is used for the user's average rating."""
    activity = positives.groupby("userId").size().rename("user_activity")
    mean_r = ratings.groupby("userId")["rating"].mean().rename("user_mean_rating")
    return pd.concat([activity, mean_r], axis=1).fillna(0)


def build_user_genre_profile(
    positives: pd.DataFrame, item_features: pd.DataFrame
) -> pd.DataFrame:
    """Each user's taste vector: the mean genre multi-hot over items they liked.
    Indexed by userId, columns = the g_ genre columns."""
    genre_cols = [c for c in item_features.columns if c.startswith(GENRE_PREFIX)]
    item_genres = item_features[genre_cols]
    merged = positives[["userId", "movieId"]].join(item_genres, on="movieId")
    profile = merged.groupby("userId")[genre_cols].mean()
    return profile.fillna(0)


# --------------------------------------------------------------------------- #
# Candidate assembly (the ranker's training/eval rows)
# --------------------------------------------------------------------------- #
def build_candidate_frame(
    recommender,
    users,
    positive_lookup: dict,
    n_candidates: int = 200,
) -> pd.DataFrame:
    """For each user: pull ALS candidates, attach als_score and a 0/1 label
    (1 if the candidate is a true positive for that user).

    Returns columns [userId, movieId, als_score, label]. Users for whom no
    candidate is a positive contribute no ranking signal and are dropped.
    """
    frames = []
    for u in users:
        cands = recommender.recommend(u, n=n_candidates)
        if not cands:
            continue
        pos = positive_lookup.get(u, set())
        labels = np.fromiter((1 if c in pos else 0 for c in cands), dtype=np.int8, count=len(cands))
        if labels.sum() == 0:
            continue  # no positive in candidate set -> nothing to learn to rank
        scores = recommender.score_pairs(u, cands)
        frames.append(
            pd.DataFrame(
                {"userId": u, "movieId": cands, "als_score": scores, "label": labels}
            )
        )
    if not frames:
        return pd.DataFrame(columns=["userId", "movieId", "als_score", "label"])
    return pd.concat(frames, ignore_index=True)


def assemble_features(
    candidate_frame: pd.DataFrame,
    user_features: pd.DataFrame,
    item_features: pd.DataFrame,
    user_genre_profile: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Join all feature groups onto candidate pairs and compute genre_affinity.

    Returns (frame_sorted_by_user, feature_columns). The frame keeps userId,
    movieId, and label alongside the features; sorting by userId is required so
    LightGBM's `group` array lines up.
    """
    df = candidate_frame.merge(user_features, on="userId", how="left")
    df = df.merge(item_features, on="movieId", how="left")

    genre_cols = [c for c in item_features.columns if c.startswith(GENRE_PREFIX)]

    # genre_affinity = user taste vector . item genre vector (row-wise dot product)
    prof = user_genre_profile.reindex(df["userId"].to_numpy())[genre_cols].fillna(0).to_numpy()
    item_g = df[genre_cols].fillna(0).to_numpy()
    df["genre_affinity"] = np.einsum("ij,ij->i", prof, item_g)

    df = df.sort_values("userId", kind="stable").reset_index(drop=True)

    non_feature = {"userId", "movieId", "label"}
    feature_cols = [c for c in df.columns if c not in non_feature]
    df[feature_cols] = df[feature_cols].fillna(0)
    return df, feature_cols


def group_sizes(df: pd.DataFrame) -> np.ndarray:
    """LightGBM `group`: number of candidate rows per user, in row order.
    Frame must already be sorted by userId."""
    return df.groupby("userId", sort=False).size().to_numpy()


def recommend_from_scores(df: pd.DataFrame, scores: np.ndarray, k: int = 10) -> dict:
    """Turn per-row ranker scores into {userId: [top-k movieIds]}."""
    tmp = df[["userId", "movieId"]].copy()
    tmp["score"] = scores
    out: dict = {}
    for uid, grp in tmp.groupby("userId", sort=False):
        top = grp.sort_values("score", ascending=False)["movieId"].head(k).tolist()
        out[uid] = top
    return out
