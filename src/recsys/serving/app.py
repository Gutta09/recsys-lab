"""FastAPI serving layer — the live demo (weeks 10-11).

Two-stage inference: candidate generation -> ranking -> (optional) SHAP 'why'.

Run:
    uvicorn recsys.serving.app:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="recsys-lab", version="0.1.0")


class Recommendation(BaseModel):
    item_id: int
    score: float
    reason: str | None = None  # SHAP-based explanation, filled in week 9


class RecommendResponse(BaseModel):
    user_id: int
    items: list[Recommendation]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: int, k: int = 10) -> RecommendResponse:
    # TODO (week 10): load ALS + LambdaMART artifacts at startup, run the two
    # stages, attach SHAP explanations, return top-k.
    return RecommendResponse(user_id=user_id, items=[])
