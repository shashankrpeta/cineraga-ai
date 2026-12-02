"""app/api/routes_recommend.py — /recommend and /memory-search endpoints."""
import time
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.schemas.recommend import (
    RecommendRequest, RecommendResponse, MovieResult,
    MemorySearchRequest, MemorySearchResponse,
)
from app.agents.graph import run_agent
from app.services.guardrails import redact
from app.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _to_movie_result(m: dict) -> MovieResult:
    return MovieResult(
        movie_id=m.get("movie_id", ""),
        title=m.get("title", "Unknown"),
        year=m.get("year"),
        language=m.get("language"),
        genres=m.get("genres") or [],
        overview=m.get("overview"),
        tmdb_rating=m.get("tmdb_rating"),
        poster_url=m.get("poster_url"),
        ott_platforms=m.get("ott_platforms") or [],
        score=m.get("score", 0.0),
        reason=m.get("reason"),
        matched_clues=m.get("matched_clues") or [],
    )


@router.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest, db: Session = Depends(get_db)):
    t0 = time.monotonic()
    logger.info(f"Recommend: session={req.session_id} query='{req.query[:80]}'")

    # Persist user message — PII (emails, phones, IDs) is masked before storage
    crud.append_conversation(db, req.session_id, "user", redact(req.query), user_id=req.user_id)

    final_state = await run_agent(
        query=req.query,
        session_id=req.session_id,
        user_id=req.user_id,
        filters=req.filters,
        top_k=req.top_k,
    )

    ranked = final_state.get("ranked_movies") or []
    answer = final_state.get("final_response") or ""

    # Persist assistant message
    crud.append_conversation(db, req.session_id, "assistant", answer, user_id=req.user_id)

    elapsed = int((time.monotonic() - t0) * 1000)
    return RecommendResponse(
        query=req.query,
        intent=final_state.get("intent") or "recommendation",
        answer=answer,
        recommendations=[_to_movie_result(m) for m in ranked],
        followup_question=final_state.get("followup_question"),
        session_id=req.session_id,
        elapsed_ms=elapsed,
        guardrail_events=final_state.get("guardrail_events") or [],
    )


@router.post("/memory-search", response_model=MemorySearchResponse)
def memory_search(req: MemorySearchRequest, db: Session = Depends(get_db)):
    """Focused cast/context search — optimized for partial memory queries."""
    from app.agents.retrieval_node import run_cast_context_search, run_semantic_search
    from app.agents.ranking_node import run_ranking
    from app.agents.intent_node import run_intent_node

    state: dict = {
        "query": req.query,
        "session_id": req.session_id,
        "user_id": None,
        "filters": {},
        "top_k": 5,
        "errors": [],
    }
    from app.services.guardrails import get_guardrail
    check = get_guardrail().check_input(req.query)
    if check.blocked:
        return MemorySearchResponse(query=req.query, results=[], answer=check.text)
    state.update(run_intent_node(state))
    state.update(run_cast_context_search(state))
    state.update(run_semantic_search(state))
    state.update(run_ranking(state))

    ranked = state.get("ranked_movies") or []
    results = [_to_movie_result(m) for m in ranked]
    top_title = results[0].title if results else "no match"
    answer = f"Most likely match: **{top_title}**" if results else "No match found."

    return MemorySearchResponse(query=req.query, results=results, answer=answer)
