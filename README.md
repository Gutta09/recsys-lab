# recsys-lab *(working title — rename later)*

A two-stage hybrid recommender system: **ALS candidate generation → LambdaMART
learning-to-rank**, with proper offline ranking evaluation, explainability, and a
live serving demo.

> Phases 1–4 — data, candidate generation, ranking, evaluation and explainability —
> are implemented and unit-tested (17/17 passing). Phases 5–6 (artifact persistence,
> serving, writeup) are still open; see the milestone table below.

## The pipeline

```
interactions ─▶ Stage 1: candidate generation (ALS / popularity)
                        │  ~200 candidates per user
                        ▼
             Stage 2: ranking (LightGBM LambdaMART)  ◀── engineered features
                        │  top-K ranked
                        ▼
             Serving: FastAPI + SHAP "why this rec"
```

## Layout

```
src/recsys/
  config.py            # all paths + hyperparameters
  data/preprocess.py   # implicit feedback, k-core filter, temporal split
  candidates/          # stage 1: popularity (baseline) + ALS
  ranking/             # stage 2: features + LambdaMART ranker
  eval/metrics.py      # Recall@K, NDCG@K, MAP, coverage  (implemented + tested)
  serving/app.py       # FastAPI inference API
scripts/download_data.py
notebooks/01_eda.md
tests/test_metrics.py
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                     # makes `recsys` importable

python scripts/download_data.py      # MovieLens (small); --dataset ml-25m for full
pytest                               # metrics tests should pass
```

## Milestones

| Phase | Weeks | What you build |
|-------|-------|----------------|
| 1. Data + EDA | 1–2 | preprocess.py, EDA notebook, popularity baseline |
| 2. Candidate gen | 3–4 | ALS (`candidates/als.py`), Recall@K |
| 3. Ranking | 5–7 | features.py + LambdaMART (`ranking/ranker.py`) |
| 4. Eval + XAI | 8–9 | full metrics suite, SHAP, ablations |
| 5. Serving | 10–11 | FastAPI + demo UI + MLflow tracking |
| 6. Report | 12+ | thesis writeup, model card, deploy |

## What's already done (Phases 1–4, 17/17 tests pass)
- `eval/metrics.py` — Recall@K / NDCG@K / MAP / coverage, unit-tested.
- `data/` — implicit-feedback build, k-core, temporal split, user-item matrix + id maps.
- `candidates/` — popularity baseline + working ALS (`implicit`).
- `ranking/features.py` — user/item/genre features + genre_affinity + candidate assembly.
- `ranking/ranker.py` — LightGBM LambdaMART learning-to-rank.
- `ranking/explain.py` — SHAP global importance + per-rec plain-English reasons.
- `ranking/ablation.py` — feature-group ablation (NDCG drop study).
- Notebooks `01_eda` → `04_explain`, each self-contained and `nbformat`-valid.

## Still to build
- **Phase 5** — persist artifacts to `models/`, load in `serving/app.py`, return
  ranked items + SHAP reasons over FastAPI; optional Streamlit/Next.js demo UI.
- **Phase 6** — thesis writeup, model card, deploy.

## Next step
Run the quickstart, then work the notebooks in order (`01_eda` → `04_explain`).
```
