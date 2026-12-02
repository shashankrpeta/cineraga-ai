"""app/schemas/recommend.py — Pydantic request/response models."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    session_id: str = Field(default="default")
    user_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=1, le=20)


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    session_id: str = Field(default="default")


class FeedbackRequest(BaseModel):
    session_id: str
    movie_id: str
    feedback_type: str  # "like" | "dislike" | "already_watched" | "saved"
    query: Optional[str] = ""
    user_id: Optional[str] = None


class PreferenceRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    preference_type: str   # "exclude_genre" | "prefer_language" | etc.
    preference_value: str


# ── Responses ─────────────────────────────────────────────────────────────────

class MovieResult(BaseModel):
    movie_id: str
    title: str
    year: Optional[int] = None
    language: Optional[str] = None
    genres: List[str] = []
    overview: Optional[str] = None
    tmdb_rating: Optional[float] = None
    poster_url: Optional[str] = None
    ott_platforms: List[str] = []
    score: float = 0.0
    reason: Optional[str] = None
    matched_clues: List[str] = []


class RecommendResponse(BaseModel):
    query: str
    intent: str
    answer: str
    recommendations: List[MovieResult]
    followup_question: Optional[str] = None
    session_id: str
    elapsed_ms: Optional[int] = None
    guardrail_events: List[Dict[str, Any]] = []


class MemorySearchResponse(BaseModel):
    query: str
    results: List[MovieResult]
    answer: str


class HealthResponse(BaseModel):
    status: str
    db: str
    vector_db: str
    movie_count: int
    llm_enabled: bool
    vector_count: int = 0
    llm_provider: str = "none"
    embedding_provider: str = "local"
    vector_db_provider: str = "chroma"
    retriever: str = "local"
    search_mode: str = "vector"
    reranker: str = "none"
    guardrail_provider: str = "none"
