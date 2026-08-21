"""Persist and reload everything the serving layer needs.

Training and serving are separate processes (and, once containerized, separate
images), so the trained models plus the feature tables they were fitted on have
to travel together. `Bundle` is that unit: save it at the end of training, load
it at API startup, and the two stages agree on feature order and id space.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from recsys.config import MODELS

BUNDLE_VERSION = 1


@dataclass
class Bundle:
    als: Any
    ranker: Any
    user_features: pd.DataFrame
    item_features: pd.DataFrame
    user_genre_profile: pd.DataFrame
    movies: pd.DataFrame
    popular_items: list
    feature_cols: list[str]
    metadata: dict

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or MODELS)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.als, path / "als.joblib")
        joblib.dump(self.ranker, path / "ranker.joblib")
        self.user_features.to_parquet(path / "user_features.parquet")
        self.item_features.to_parquet(path / "item_features.parquet")
        self.user_genre_profile.to_parquet(path / "user_genre_profile.parquet")
        self.movies.to_parquet(path / "movies.parquet")

        meta = dict(self.metadata)
        meta.update(
            bundle_version=BUNDLE_VERSION,
            feature_cols=self.feature_cols,
            popular_items=[int(i) for i in self.popular_items[:500]],
            saved_at=datetime.now(timezone.utc).isoformat(),
        )
        (path / "metadata.json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "Bundle":
        path = Path(path or MODELS)
        meta_file = path / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(
                f"No trained bundle at {path}. Run: python scripts/train.py"
            )
        meta = json.loads(meta_file.read_text())
        if meta.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(
                f"Bundle version {meta.get('bundle_version')} != expected {BUNDLE_VERSION}; retrain."
            )

        return cls(
            als=joblib.load(path / "als.joblib"),
            ranker=joblib.load(path / "ranker.joblib"),
            user_features=pd.read_parquet(path / "user_features.parquet"),
            item_features=pd.read_parquet(path / "item_features.parquet"),
            user_genre_profile=pd.read_parquet(path / "user_genre_profile.parquet"),
            movies=pd.read_parquet(path / "movies.parquet"),
            popular_items=meta["popular_items"],
            feature_cols=meta["feature_cols"],
            metadata=meta,
        )
