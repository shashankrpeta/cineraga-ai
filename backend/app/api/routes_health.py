"""app/api/routes_health.py — Health check endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.schemas.recommend import HealthResponse
from app.services.vector_service import get_vector_service
from app.config import get_settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    settings = get_settings()
    try:
        movie_count = crud.count_movies(db)
        db_status = "ok"
    except Exception:
        movie_count = 0
        db_status = "error"

    vec_count = 0
    try:
        vec_count = get_vector_service().count() if settings.retriever == "local" else 0
        vec_status = "ok"
    except Exception:
        vec_status = "error"

    return HealthResponse(
        status="ok",
        db=db_status,
        vector_db=vec_status,
        movie_count=movie_count,
        llm_enabled=settings.is_llm_enabled,
        vector_count=vec_count,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        vector_db_provider=settings.vector_db_provider,
        retriever=settings.retriever,
        search_mode=settings.search_mode,
        reranker=settings.reranker,
        guardrail_provider=settings.guardrail_provider,
    )
