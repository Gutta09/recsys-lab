"""Central configuration. Keep all paths and hyperparameters here so notebooks,
scripts, and the serving app all agree on where things live."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project root = two levels up from this file (src/recsys/config.py -> project root)
ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


@dataclass
class DataConfig:
    # MovieLens 25M is the default. Swap to "ml-latest-small" for fast iteration.
    dataset: str = "ml-latest-small"  # or "ml-25m"
    min_interactions_per_user: int = 5
    min_interactions_per_item: int = 5
    # Ratings >= this are treated as a positive (implicit) interaction.
    positive_threshold: float = 4.0
    # Leave-one-out or temporal split for evaluation.
    split: str = "temporal"  # "temporal" | "leave_one_out"
    test_frac: float = 0.2


@dataclass
class ALSConfig:
    factors: int = 128
    regularization: float = 0.05
    iterations: int = 20
    n_candidates: int = 200  # how many items stage-1 hands to the ranker


@dataclass
class RankerConfig:
    objective: str = "lambdarank"
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 63
    eval_at: tuple[int, ...] = (5, 10, 20)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    als: ALSConfig = field(default_factory=ALSConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    seed: int = 42


CONFIG = Config()
