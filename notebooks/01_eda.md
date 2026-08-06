# Notebook 01 — Exploratory Data Analysis (Weeks 1–2)

> Placeholder outline. Create `01_eda.ipynb` from this once you've downloaded data
> (`python scripts/download_data.py`).

## Goals
1. Understand the interaction data before modeling.
2. Establish the popularity baseline number.

## Checklist
- [ ] Load `ratings.csv`, `movies.csv`
- [ ] Basic stats: #users, #items, #interactions, sparsity
- [ ] Rating distribution; long-tail / popularity distribution (log-log plot)
- [ ] Interactions per user & per item (histograms) — motivates k-core filtering
- [ ] Temporal span; interactions over time — motivates temporal split
- [ ] Genre distribution; most/least popular items
- [ ] Build interactions with `recsys.data.build_interactions` and re-check stats
- [ ] Temporal split with `recsys.data.temporal_split`
- [ ] Popularity baseline: fit `PopularityRecommender`, report Recall@10 / NDCG@10
      with `recsys.eval.evaluate_ranking` — this is the number to beat.

## Notes
Record every decision (thresholds, filtering) here — it becomes your report's
"Data" section and shows methodological rigor to examiners.
