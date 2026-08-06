"""Turn raw MovieLens ratings into a clean implicit-feedback interaction table
and split it into train/test.

Phase 1 deliverable. Fill in the TODOs during weeks 1-2.
"""

from __future__ import annotations

import pandas as pd

from recsys.config import CONFIG, DATA_RAW


def load_ratings(dataset: str | None = None) -> pd.DataFrame:
    """Load raw ratings.csv -> columns [userId, movieId, rating, timestamp]."""
    dataset = dataset or CONFIG.data.dataset
    path = DATA_RAW / dataset / "ratings.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py --dataset {dataset}"
        )
    return pd.read_csv(path)


def build_interactions(ratings: pd.DataFrame) -> pd.DataFrame:
    """Filter to implicit positives and drop sparse users/items (k-core)."""
    cfg = CONFIG.data
    df = ratings[ratings["rating"] >= cfg.positive_threshold].copy()

    # Iterative k-core filtering: repeat until every user/item clears the floor.
    while True:
        u_counts = df["userId"].value_counts()
        i_counts = df["movieId"].value_counts()
        keep_u = u_counts[u_counts >= cfg.min_interactions_per_user].index
        keep_i = i_counts[i_counts >= cfg.min_interactions_per_item].index
        before = len(df)
        df = df[df["userId"].isin(keep_u) & df["movieId"].isin(keep_i)]
        if len(df) == before:
            break
    return df.reset_index(drop=True)


def temporal_split(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user temporal split: earliest interactions train, latest test.
    This avoids the leakage you'd get from a random split in a recsys."""
    cfg = CONFIG.data
    interactions = interactions.sort_values("timestamp")
    train_parts, test_parts = [], []
    for _, grp in interactions.groupby("userId", sort=False):
        n_test = max(1, int(len(grp) * cfg.test_frac))
        train_parts.append(grp.iloc[:-n_test])
        test_parts.append(grp.iloc[-n_test:])
    train = pd.concat(train_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)
    return train, test
