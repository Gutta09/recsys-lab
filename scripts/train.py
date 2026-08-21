"""Train the full two-stage pipeline and persist a serving bundle.

    python scripts/train.py                    # ml-latest-small
    python scripts/train.py --dataset ml-25m --mlflow

Splitting deserves a note, because it is the easy thing to get wrong here.
ALS is fitted with `filter_already_liked_items`, so any item it recommends is by
construction one the user did *not* interact with in ALS's own training data.
Labelling those candidates from that same data would therefore produce all-zero
labels and a ranker that learns nothing. So the train half is split again in
time: the earlier part fits ALS, the later part supplies the ranker's labels,
and the untouched test split measures all three models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.artifacts import Bundle  # noqa: E402
from recsys.candidates.als import ALSRecommender  # noqa: E402
from recsys.candidates.popularity import PopularityRecommender  # noqa: E402
from recsys.config import CONFIG, DATA_RAW, REPORTS  # noqa: E402
from recsys.data.matrix import build_user_item_matrix  # noqa: E402
from recsys.data.preprocess import build_interactions, load_ratings, temporal_split  # noqa: E402
from recsys.eval.metrics import evaluate_ranking  # noqa: E402
from recsys.ranking.features import (  # noqa: E402
    assemble_features,
    build_candidate_frame,
    build_item_features,
    build_user_features,
    build_user_genre_profile,
    group_sizes,
)
from recsys.ranking.ranker import LambdaMartRanker  # noqa: E402

KS = (5, 10, 20)


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def positives_by_user(df: pd.DataFrame) -> dict:
    return df.groupby("userId")["movieId"].apply(set).to_dict()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=CONFIG.data.dataset)
    parser.add_argument("--k-serve", type=int, default=10)
    parser.add_argument("--mlflow", action="store_true", help="log run to MLflow")
    parser.add_argument("--max-eval-users", type=int, default=2000)
    args = parser.parse_args()

    CONFIG.data.dataset = args.dataset
    started = time.time()

    # ---------------------------------------------------------------- data
    log(f"loading {args.dataset}")
    ratings = load_ratings(args.dataset)
    movies = pd.read_csv(DATA_RAW / args.dataset / "movies.csv")
    interactions = build_interactions(ratings)
    log(f"{len(interactions):,} positives · {interactions.userId.nunique():,} users "
        f"· {interactions.movieId.nunique():,} items")

    train_full, test = temporal_split(interactions)
    als_train, rank_train = temporal_split(train_full)
    log(f"split: als_train={len(als_train):,} rank_train={len(rank_train):,} test={len(test):,}")

    catalog_size = train_full["movieId"].nunique()

    # ------------------------------------------------------------- stage 1
    log("fitting ALS")
    ui, user_map, item_map = build_user_item_matrix(als_train)
    als = ALSRecommender(
        factors=CONFIG.als.factors,
        regularization=CONFIG.als.regularization,
        iterations=CONFIG.als.iterations,
        random_state=CONFIG.seed,
    ).fit(ui, user_map, item_map)

    popularity = PopularityRecommender().fit(als_train)

    # ------------------------------------------------------------ features
    log("building feature tables")
    item_features = build_item_features(als_train, movies)
    user_features = build_user_features(als_train, ratings)
    genre_profile = build_user_genre_profile(als_train, item_features)

    # ------------------------------------------------------------- stage 2
    log("assembling ranker training data")
    rank_pos = positives_by_user(rank_train)
    rank_users = [u for u in rank_pos if u in user_map.id_to_idx]
    cand_frame = build_candidate_frame(
        als, rank_users, rank_pos, n_candidates=CONFIG.als.n_candidates
    )
    if cand_frame.empty:
        raise SystemExit("no labelled candidates — check the split configuration")

    assembled, feature_cols = assemble_features(
        cand_frame, user_features, item_features, genre_profile
    )
    log(f"{len(assembled):,} candidate rows · {len(feature_cols)} features "
        f"· {assembled.label.sum():,} positives")

    # Group-aware split so a user's candidates never straddle train and val.
    users_sorted = assembled["userId"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(CONFIG.seed)
    rng.shuffle(users_sorted)
    n_val = max(1, int(len(users_sorted) * 0.2))
    val_users = set(users_sorted[:n_val])

    is_val = assembled["userId"].isin(val_users)
    tr, va = assembled[~is_val], assembled[is_val]

    log(f"training LambdaMART on {tr.userId.nunique():,} users "
        f"(validating on {va.userId.nunique():,})")
    ranker = LambdaMartRanker(
        n_estimators=CONFIG.ranker.n_estimators,
        learning_rate=CONFIG.ranker.learning_rate,
        num_leaves=CONFIG.ranker.num_leaves,
        eval_at=CONFIG.ranker.eval_at,
        random_state=CONFIG.seed,
    ).fit(
        tr[feature_cols], tr["label"], group_sizes(tr),
        va[feature_cols], va["label"], group_sizes(va),
    )

    # ---------------------------------------------------------- evaluation
    log("evaluating on the held-out test split")
    test_pos = positives_by_user(test)
    eval_users = [u for u in test_pos if u in user_map.id_to_idx]
    if len(eval_users) > args.max_eval_users:
        eval_users = list(rng.choice(eval_users, args.max_eval_users, replace=False))
    ground_truth = {u: test_pos[u] for u in eval_users}
    log(f"{len(eval_users):,} evaluable users")

    pop_recs = {u: popularity.recommend(n=max(KS)) for u in eval_users}
    als_recs = {u: als.recommend(u, n=max(KS)) for u in eval_users}

    two_stage: dict = {}
    for u in eval_users:
        cands = als.recommend(u, n=CONFIG.als.n_candidates)
        if not cands:
            two_stage[u] = []
            continue
        frame = pd.DataFrame(
            {"userId": u, "movieId": cands, "als_score": als.score_pairs(u, cands)}
        )
        rows, _ = assemble_features(frame, user_features, item_features, genre_profile)
        X = rows.reindex(columns=feature_cols, fill_value=0.0).astype("float64")
        scores = ranker.predict(X)
        order = np.argsort(scores)[::-1][: max(KS)]
        two_stage[u] = rows.iloc[order]["movieId"].tolist()

    results = {
        "popularity": evaluate_ranking(pop_recs, ground_truth, KS, catalog_size),
        "als_only": evaluate_ranking(als_recs, ground_truth, KS, catalog_size),
        "two_stage": evaluate_ranking(two_stage, ground_truth, KS, catalog_size),
    }

    print()
    header = f"{'model':<14}" + "".join(f"{f'ndcg@{k}':>10}" for k in KS) + \
             "".join(f"{f'recall@{k}':>11}" for k in KS) + f"{'coverage':>10}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        row = f"{name:<14}"
        row += "".join(f"{m[f'ndcg@{k}']:>10.4f}" for k in KS)
        row += "".join(f"{m[f'recall@{k}']:>11.4f}" for k in KS)
        row += f"{m.get('coverage', 0):>10.4f}"
        print(row)
    print()

    # ------------------------------------------------------------- persist
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))

    metadata = {
        "dataset": args.dataset,
        "n_users": int(len(user_map)),
        "n_items": int(len(item_map)),
        "catalog_size": int(catalog_size),
        "n_candidates": CONFIG.als.n_candidates,
        "train_seconds": round(time.time() - started, 1),
        "metrics": results,
        "top_features": {
            k: float(v) for k, v in list(ranker.feature_importance().items())[:15]
        },
    }
    bundle = Bundle(
        als=als,
        ranker=ranker,
        user_features=user_features,
        item_features=item_features,
        user_genre_profile=genre_profile,
        movies=movies,
        popular_items=popularity.recommend(n=500),
        feature_cols=feature_cols,
        metadata=metadata,
    )
    path = bundle.save()
    log(f"bundle saved to {path}")

    if args.mlflow:
        import mlflow

        mlflow.set_experiment("recsys-lab")
        with mlflow.start_run():
            mlflow.log_params({
                "dataset": args.dataset,
                "als_factors": CONFIG.als.factors,
                "als_iterations": CONFIG.als.iterations,
                "n_candidates": CONFIG.als.n_candidates,
                "ranker_estimators": CONFIG.ranker.n_estimators,
                "ranker_leaves": CONFIG.ranker.num_leaves,
            })
            for model_name, metrics in results.items():
                for metric, value in metrics.items():
                    mlflow.log_metric(f"{model_name}.{metric}".replace("@", "_at_"), value)
            mlflow.log_artifacts(str(path), artifact_path="bundle")
        log("logged run to MLflow")

    log(f"done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
