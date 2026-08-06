"""Tests for feature grouping + phrase humanization (no shap/lightgbm needed)."""

from recsys.ranking import group_features, humanize


def test_group_features_partitions_all_columns():
    cols = [
        "als_score",
        "genre_affinity",
        "item_pop",
        "item_mean_rating",
        "item_year",
        "g_Action",
        "g_Comedy",
        "user_activity",
        "user_mean_rating",
        "mystery_feature",
    ]
    groups = group_features(cols)
    assert groups["als"] == ["als_score"]
    assert groups["genre_affinity"] == ["genre_affinity"]
    assert set(groups["item_meta"]) == {"item_pop", "item_mean_rating", "item_year"}
    assert set(groups["item_genres"]) == {"g_Action", "g_Comedy"}
    assert set(groups["user"]) == {"user_activity", "user_mean_rating"}
    assert groups["other"] == ["mystery_feature"]

    # every column landed in exactly one group
    flat = [c for cols in groups.values() for c in cols]
    assert sorted(flat) == sorted(cols)


def test_humanize_known_and_genre_and_fallback():
    assert "similar users" in humanize("als_score")
    assert "Action" in humanize("g_Action")
    assert humanize("weird_unmapped") == "weird_unmapped"
