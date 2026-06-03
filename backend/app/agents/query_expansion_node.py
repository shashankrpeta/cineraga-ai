"""app/agents/query_expansion_node.py — LLM query expansion for better ChromaDB results.

Improvements:
- Intent-aware expansion (different strategy per intent type)
- Skip expansion for filmography/director queries (exact match more important)
- Better system prompt
- Caps expansion at 60 words to avoid diluting the query
"""
from __future__ import annotations
from typing import Dict

from app.services.llm_service import get_llm_service
from app.utils.logging import get_logger

logger = get_logger(__name__)

EXPANSION_SYSTEM = """You are a movie search query optimizer for an Indian cinema recommendation system.
Expand the user's query into a richer search string that finds better semantic matches.

Rules:
- Add synonyms, themes, moods, related genres, and descriptive words
- Keep all actor names, character names, and movie titles EXACTLY as given
- Add Indian cinema context (Telugu/Hindi/Tamil etc) when mentioned
- Output ONLY the expanded search string — no explanation, no quotes
- Maximum 60 words
- Never add actor names or movie titles not in the original query"""

EXPANSION_PROMPTS = {
    "recommendation": (
        "User wants a movie recommendation. "
        "Expand with mood, themes, genres, and descriptive words:\n"
        "Query: {query}\nGenres: {genres}\nMoods: {moods}"
    ),
    "similar_movie": (
        "User wants movies similar to a reference. "
        "Expand with themes, tone, and style similar to the reference:\n"
        "Query: {query}\nReference: {reference}"
    ),
    "partial_memory_lookup": (
        "User is trying to identify a movie from clues. "
        "Expand with related cast, role descriptions, and story themes:\n"
        "Query: {query}\nActors: {actors}\nRole context: {role_context}"
    ),
    "latest_release": (
        "User wants recent releases. "
        "Expand with recency indicators and genre context:\n"
        "Query: {query}\nGenres: {genres}"
    ),
}

# Intents where expansion is skipped — exact matching more important
SKIP_EXPANSION_INTENTS = {
    "actor_filmography",
    "director_search",
    "preference_update",
}


def run_query_expansion(state: Dict) -> Dict:
    intent = state.get("intent", "recommendation")
    query = state["query"]

    # Skip expansion for exact lookup intents
    if intent in SKIP_EXPANSION_INTENTS:
        return {"expanded_query": query}

    llm = get_llm_service()
    if not llm.enabled:
        return {"expanded_query": query}

    entities = state.get("extracted_entities") or {}

    try:
        template = EXPANSION_PROMPTS.get(intent, EXPANSION_PROMPTS["recommendation"])
        prompt = template.format(
            query=query,
            genres=", ".join(entities.get("genres") or []) or "not specified",
            moods=", ".join(entities.get("moods") or []) or "not specified",
            actors=", ".join(entities.get("actors") or []) or "not specified",
            role_context=", ".join(entities.get("role_context") or []) or "not specified",
            reference=entities.get("reference_movie") or "not specified",
        )

        expanded = llm.generate(prompt, system=EXPANSION_SYSTEM, max_tokens=80)
        expanded = expanded.strip().strip('"').strip("'")

        if expanded and len(expanded) > 5:
            logger.info(f"[QueryExpansion] '{query}' → '{expanded[:80]}'")
            return {"expanded_query": expanded}

    except Exception as e:
        logger.warning(f"[QueryExpansion] Failed (non-fatal): {e}")

    return {"expanded_query": query}
