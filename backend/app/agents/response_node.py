"""app/agents/response_node.py — Generate final response (LLM or smart template).

Improvements:
- Intent-specific response templates
- Clean reason field — no HTML, no duplicate score text
- Actor filmography response format
- Director search response format
- Partial memory lookup — clear "Most likely: X" format
- Fallback message displayed cleanly
"""
from __future__ import annotations
import re
from typing import Dict, List

from app.services.llm_service import get_llm_service
from app.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are CineRaga AI, an expert in Telugu and Indian cinema.
Given a user query and retrieved movie data, write a helpful, warm recommendation response.

Rules:
- Explain specifically why each movie matches the user's query
- Mention relevant actors, themes, mood, and what makes it a good match
- For partial memory queries, say "Most likely: [Movie]" and explain the match
- For actor filmography, list movies chronologically with brief descriptions
- Keep response under 250 words total
- Only recommend movies listed under "Matched movies"; never mention any other movie
- Write every movie title in bold, e.g. **Jersey** (titles are checked against the retrieved list)
- Never invent movie details not in the provided data
- Be conversational and enthusiastic about Indian cinema"""


def _clean_reason(raw: str) -> str:
    """Strip HTML tags and duplicate score text from reason field."""
    if not raw:
        return ""
    # Remove HTML tags
    clean = re.sub(r'<[^>]+>', '', raw)
    # Remove "Match score: XX%" which shows separately in UI
    clean = re.sub(r'Match score:\s*\d+%\.?', '', clean)
    # Clean up extra whitespace and punctuation
    clean = re.sub(r'\s+', ' ', clean).strip().strip('.')
    return clean


def _build_template_response(
    query: str,
    ranked: List[Dict],
    intent: str,
    entities: Dict,
    fallback_message: str,
) -> str:
    """Smart template responses — used when LLM is not available."""

    if not ranked:
        base = "I couldn't find movies matching your query. Try rephrasing or using different filters."
        return f"{fallback_message}\n\n{base}" if fallback_message else base

    top = ranked[0]

    # Preference update
    if intent == "preference_update":
        query_lower = query.lower()
        if any(w in query_lower for w in ["don't", "dislike", "hate", "avoid", "no "]):
            return "Got it! I've saved your preference and will avoid those in future recommendations."
        else:
            return "Got it! I've noted your preference. I'll include more of these in future recommendations."

    # Partial memory lookup
    if intent == "partial_memory_lookup":
        clues = ", ".join(top.get("matched_clues") or [])
        response = f"**Most likely movie: {top['title']}** ({top.get('year', '?')})\n\n"
        if clues:
            response += f"Matched based on: {clues}\n\n"
        if top.get("overview"):
            response += f"{top['overview'][:150]}...\n\n"
        if len(ranked) > 1:
            alts = ", ".join(f"{m['title']} ({m.get('year', '?')})" for m in ranked[1:3])
            response += f"Other possibilities: {alts}"
        return response.strip()

    # Actor filmography
    if intent == "actor_filmography":
        actors = entities.get("actors", [])
        actor_name = actors[0].title() if actors else "this actor"
        response = f"Here are movies featuring **{actor_name}**:\n\n"
        for m in ranked:
            year = m.get("year", "?")
            genres = ", ".join(m.get("genres") or [])
            rating = f"⭐ {m['tmdb_rating']:.1f}" if m.get("tmdb_rating") else ""
            overview_short = (m.get("overview") or "")[:80]
            response += f"• **{m['title']}** ({year})"
            if genres:
                response += f" — {genres}"
            if rating:
                response += f" {rating}"
            if overview_short:
                response += f"\n  _{overview_short}..._"
            response += "\n"
        return response.strip()

    # Director search
    if intent == "director_search":
        directors = entities.get("directors", [])
        director_name = directors[0].title() if directors else "this director"
        response = f"Here are movies directed by **{director_name}**:\n\n"
        for m in ranked:
            year = m.get("year", "?")
            genres = ", ".join(m.get("genres") or [])
            rating = f"⭐ {m['tmdb_rating']:.1f}" if m.get("tmdb_rating") else ""
            response += f"• **{m['title']}** ({year})"
            if genres:
                response += f" — {genres}"
            if rating:
                response += f" {rating}"
            response += "\n"
        return response.strip()

    # Similar movie
    if intent == "similar_movie":
        ref = entities.get("reference_movie") or "your reference movie"
        response = f"Based on your interest in *{ref}*, here are similar movies:\n\n"
        response += f"**{top['title']}** ({top.get('year', '?')}) — best match"
        if top.get("overview"):
            response += f": {top['overview'][:100]}..."
        response += "\n\n"
        for m in ranked[1:4]:
            response += f"• **{m['title']}** ({m.get('year', '?')})\n"
        return response.strip()

    # General recommendation
    titles_with_year = [f"{m['title']} ({m.get('year', '?')})" for m in ranked]
    response = "Here are my top picks for your query:\n\n"
    response += f"**{top['title']}** ({top.get('year', '?')}) — best match"
    if top.get("overview"):
        response += f": {top['overview'][:120]}..."
    response += "\n\n"
    for t in titles_with_year[1:3]:
        response += f"• {t}\n"
    if len(titles_with_year) > 3:
        response += f"\nAlso consider: {', '.join(titles_with_year[3:])}"
    return response.strip()


def run_response(state: Dict) -> Dict:
    query = state.get("query", "")
    intent = state.get("intent", "recommendation")
    ranked = state.get("ranked_movies") or []
    rag_context = state.get("rag_context", "")
    fallback_message = state.get("fallback_message") or ""
    entities = state.get("extracted_entities") or {}

    llm = get_llm_service()
    answer = ""

    # Try LLM response first
    if llm.enabled and ranked:
        prompt = (
            f"User query: {query}\n"
            f"Intent: {intent}\n\n"
            f"Retrieved movie data:\n{rag_context}\n\n"
            "Write a concise, warm recommendation response explaining why these movies match."
        )
        answer = llm.generate(prompt, system=SYSTEM_PROMPT, max_tokens=400)

    # Output guardrail: the LLM may only recommend movies that retrieval returned
    guardrail_events = []
    if answer:
        from app.services.guardrails import get_guardrail
        check = get_guardrail().check_output(
            answer, query=query, grounding_source=rag_context or "",
            retrieved_titles=[m.get("title", "") for m in ranked],
            catalog_titles=_catalog_titles(),
        )
        if check.action != "NONE":
            logger.warning(f"[Guardrail] LLM answer rejected ({check.policy}): {check.details}")
            guardrail_events.append(check.event("output"))
            answer = ""  # fall back to the deterministic, grounded template

    # Fall back to template if LLM unavailable, empty or ungrounded
    if not answer:
        answer = _build_template_response(query, ranked, intent, entities, fallback_message)
    elif fallback_message:
        answer = f"{fallback_message}\n\n{answer}"

    # Build clean reason text for each movie card
    for movie in ranked:
        raw_reason = movie.get("reason", "")
        if raw_reason:
            movie["reason"] = _clean_reason(raw_reason)
        else:
            # Build a clean reason from available data
            genres = ", ".join(movie.get("genres") or [])
            clues = ", ".join(movie.get("matched_clues") or [])
            overview = (movie.get("overview") or "")[:120]

            parts = []
            if genres:
                parts.append(genres)
            if clues:
                parts.append(f"Matched: {clues}")
            if overview and not clues:
                parts.append(overview)

            movie["reason"] = ". ".join(parts)

    return {"final_response": answer, "ranked_movies": ranked, "guardrail_events": guardrail_events}


_TITLE_CACHE: Dict[str, object] = {}


def _catalog_titles() -> List[str]:
    """All movie titles, cached briefly — lets the grounding check spot catalog movies
    the LLM mentions without them having been retrieved."""
    import time
    now = time.monotonic()
    if _TITLE_CACHE.get("at") and now - _TITLE_CACHE["at"] < 300:
        return _TITLE_CACHE["titles"]
    from app.db.database import SessionLocal
    from app.db.models import Movie
    db = SessionLocal()
    try:
        titles = [r.title for r in db.query(Movie.title).all()]
    finally:
        db.close()
    _TITLE_CACHE.update(at=now, titles=titles)
    return titles
