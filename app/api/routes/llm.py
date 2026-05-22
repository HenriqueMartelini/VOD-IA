"""REST endpoints for VodRec-Transformer and VodChat."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import ensure_user_access, get_current_user
from app.models.schemas_db import ViewHistory
from app.services import llm_recommendation_service as svc
from app.services.user_service import get_user_or_raise

router = APIRouter(prefix="/llm", tags=["llm"])


class RecommendationItem(BaseModel):
    content_id: int
    score: float
    title: str | None = None
    genres: list[str] = Field(default_factory=list)
    reason: str | None = None


class RecommendationsResponse(BaseModel):
    model_version: str
    strategy: str
    total_views: int
    recommendations: list[RecommendationItem]
    top_explanation: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str


class ModelInfoResponse(BaseModel):
    loaded: bool
    vodrec: dict | None = None
    vodchat: dict | None = None


def _load_user_history(db: Session, user_id: int) -> list[int]:
    rows = (
        db.query(ViewHistory.content_id)
        .filter(ViewHistory.user_id == user_id)
        .order_by(ViewHistory.started_at.asc())
        .all()
    )
    return [int(row[0]) for row in rows]


@router.get(
    "/recommendations/{user_id}",
    response_model=RecommendationsResponse,
    summary="Recommendations from VodRec-Transformer (optional VodChat explanation).",
)
def get_recommendations(
    user_id: int,
    k: Annotated[int, Query(ge=1, le=100)] = 20,
    with_explanation: bool = False,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> RecommendationsResponse:
    ensure_user_access(current_user, user_id)
    get_user_or_raise(db, user_id)

    history = _load_user_history(db, user_id)
    if not history:
        return RecommendationsResponse(
            model_version="vodrec-unloaded",
            strategy="empty_history",
            total_views=0,
            recommendations=[],
            top_explanation=None,
        )

    if not svc.get_model_info().get("loaded"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM models are not loaded",
        )

    try:
        result = svc.get_recommendations(
            history_content_ids=history,
            k=k,
            with_explanation=with_explanation,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return RecommendationsResponse(**result)


@router.post(
    "/chat/{user_id}",
    response_model=ChatResponse,
    summary="Conversational chat with VodChat.",
)
def chat(
    user_id: int,
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> ChatResponse:
    ensure_user_access(current_user, user_id)
    get_user_or_raise(db, user_id)

    history = _load_user_history(db, user_id)
    if not svc.get_model_info().get("loaded"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM models are not loaded",
        )
    try:
        result = svc.chat_message(
            user_message=payload.message,
            history_content_ids=history,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return ChatResponse(**result)


@router.get("/info", response_model=ModelInfoResponse, summary="Loaded LLM model metadata.")
def info() -> ModelInfoResponse:
    return ModelInfoResponse(**svc.get_model_info())
