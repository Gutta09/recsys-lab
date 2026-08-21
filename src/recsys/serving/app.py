"""FastAPI serving layer for the two-stage recommender.

    uvicorn recsys.serving.app:app --reload

Endpoints:
    GET /health     liveness  — process is up
    GET /ready      readiness — model bundle is loaded and answering
    GET /metrics    Prometheus scrape target
    GET /recommend/{user_id}?k=10&explain=true
    GET /model      what's actually loaded, and how it scored offline
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from recsys.serving.inference import RecommenderService

log = logging.getLogger("recsys.serving")

# Loaded once at startup; None until then, and left None if loading fails so
# that /health still answers (the pod is alive) while /ready reports false.
_service: RecommenderService | None = None
_load_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service, _load_error
    try:
        path = os.getenv("RECSYS_MODEL_DIR") or None
        _service = RecommenderService.from_disk(path)
        meta = _service.bundle.metadata
        log.info("loaded bundle: %s users, %s items", meta.get("n_users"), meta.get("n_items"))
    except Exception as exc:  # noqa: BLE001 - surfaced through /ready
        _load_error = str(exc)
        log.error("model load failed: %s", exc)
    yield


app = FastAPI(title="recsys-lab", version="0.1.0", lifespan=lifespan)


class Recommendation(BaseModel):
    item_id: int
    title: str | None = None
    score: float
    reasons: list[str] = []


class RecommendResponse(BaseModel):
    user_id: int
    cold_start: bool
    items: list[Recommendation]


def _require_service() -> RecommenderService:
    if _service is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {_load_error}")
    return _service


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    if _service is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {_load_error}")
    return {"status": "ready"}


@app.get("/model")
def model_info() -> dict:
    svc = _require_service()
    return svc.bundle.metadata


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    k: int = Query(10, ge=1, le=100),
    explain: bool = True,
) -> RecommendResponse:
    svc = _require_service()
    items = svc.recommend(user_id, k=k, explain=explain)
    return RecommendResponse(
        user_id=user_id,
        cold_start=not svc.knows_user(user_id),
        items=[
            Recommendation(
                item_id=i.item_id, title=i.title, score=i.score, reasons=i.reasons
            )
            for i in items
        ],
    )


# Exposes /metrics for Prometheus; the request-rate series it publishes is what
# the KEDA autoscaler scales on.
try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:  # pragma: no cover - optional in local dev
    log.warning("prometheus_fastapi_instrumentator not installed; /metrics disabled")
