"""app/agents/ranking_node.py — Merge candidates, rank, and apply graceful fallback.

Improvements:
- Passes extracted_entities to ranking service for mood/context scoring
- Better fallback message generation
- For actor_filmography intent, skip hard genre filters
"""
from __future__ import annotations
from typing import Dict, List

from app.services.ranking_service import rank_candidates, _passes_hard_filters
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _merge_candidates(semantic: List[Dict], cast_ctx: List[Dict]) -> List[Dict]:
    """Merge semantic and cast context candidates, keeping best scores."""
    pool: Dict[str, Dict] = {}

    for c in semantic:
        mid = c.get("movie_id")
        if mid:
            pool[mid] = dict(c)

    for c in cast_ctx:
        mid = c.get("movie_id")
        if mid:
            if mid in pool:
                # Keep higher scores
                pool[mid]["cast_context_score"] = max(
                    pool[mid].get("cast_context_score", 0),
                    c.get("cast_context_score", 0),
                )
                pool[mid]["semantic_score"] = max(
                    pool[mid].get("semantic_score", 0),
                    c.get("semantic_score", 0),
                )
                # Merge matched clues
                existing_clues = pool[mid].get("matched_clues") or []
                new_clues = c.get("matched_clues") or []
                pool[mid]["matched_clues"] = list(set(existing_clues + new_clues))
            else:
                pool[mid] = dict(c)

    return list(pool.values())


def _build_fallback_message(original_filters: Dict, relaxed_filters: Dict) -> str:
    removed = []
    if "year_min" in original_filters and "year_min" not in relaxed_filters:
        yr = original_filters.get("year_min")
        yr2 = original_filters.get("year_max", yr)
        removed.append(f"year: {yr}" if yr == yr2 else f"year: {yr}–{yr2}")

    if "genre" in original_filters and "genre" not in relaxed_filters:
        genres = ", ".join(original_filters["genre"])
        removed.append(f"genre: {genres}")

    if "language" in original_filters and "language" not in relaxed_filters:
        langs = ", ".join(original_filters["language"])
        removed.append(f"language: {langs}")

    if not removed:
        return ""

    relaxed_desc = " and ".join(removed)
    return (
        f"I couldn't find exact matches for all your filters. "
        f"Here are the best results after relaxing the **{relaxed_desc}** filter."
    )


def run_ranking(state: Dict) -> Dict:
    semantic = state.get("semantic_candidates") or []
    cast_ctx = state.get("cast_context_candidates") or []
    filters = state.get("filters") or {}
    preferences = state.get("memory_preferences") or []
    entities = state.get("extracted_entities") or {}
    top_k = state.get("top_k", 5)
    intent = state.get("intent", "recommendation")

    merged = _merge_candidates(semantic, cast_ctx)
    logger.info(f"[Ranking] {len(merged)} merged candidates, top_k={top_k}")

    if not merged:
        return {
            "ranked_movies": [],
            "fallback_message": "No movies found. Try rephrasing or using broader filters.",
        }

    is_recency = intent == "latest_release"

    # For filmography intents — skip hard genre/year filters
    # User wants ALL movies by that actor regardless of other filters
    filmography_intents = ("actor_filmography", "director_search")
    if intent in filmography_intents:
        soft_filters = {k: v for k, v in filters.items()
                        if k not in ("genre", "year_min", "year_max")}
        ranked = rank_candidates(
            merged, filters=soft_filters,
            preferences=preferences, entities=entities,
            top_k=max(top_k, 20),  # Show more results for filmography
        )
        if ranked:
            return {"ranked_movies": ranked, "fallback_message": None}

    # ── Attempt 1: all hard filters ───────────────────────────────────────────
    ranked = rank_candidates(
        merged, filters=filters,
        preferences=preferences, entities=entities,
        is_recency_query=is_recency, top_k=top_k,
    )
    if ranked:
        return {"ranked_movies": ranked, "fallback_message": None}

    logger.info("[Ranking] Zero results — trying graceful fallbacks.")

    # ── Attempt 2: relax year filter ──────────────────────────────────────────
    if filters.get("year_min") or filters.get("year_max"):
        relaxed = {k: v for k, v in filters.items()
                   if k not in ("year_min", "year_max")}
        ranked = rank_candidates(merged, filters=relaxed,
                                 preferences=preferences, entities=entities,
                                 top_k=top_k)
        if ranked:
            return {"ranked_movies": ranked,
                    "fallback_message": _build_fallback_message(filters, relaxed)}

    # ── Attempt 3: relax genre filter ─────────────────────────────────────────
    if filters.get("genre"):
        relaxed = {k: v for k, v in filters.items() if k != "genre"}
        ranked = rank_candidates(merged, filters=relaxed,
                                 preferences=preferences, entities=entities,
                                 top_k=top_k)
        if ranked:
            return {"ranked_movies": ranked,
                    "fallback_message": _build_fallback_message(filters, relaxed)}

    # ── Attempt 4: language only ──────────────────────────────────────────────
    if filters.get("language"):
        relaxed = {"language": filters["language"]}
        ranked = rank_candidates(merged, filters=relaxed,
                                 preferences=preferences, entities=entities,
                                 top_k=top_k)
        if ranked:
            return {"ranked_movies": ranked,
                    "fallback_message": _build_fallback_message(filters, relaxed)}

    # ── Attempt 5: no filters ─────────────────────────────────────────────────
    ranked = rank_candidates(merged, filters={},
                             preferences=preferences, entities=entities,
                             top_k=top_k)
    if ranked:
        msg = "I couldn't find exact matches. Here are my best overall recommendations."
        return {"ranked_movies": ranked, "fallback_message": msg}

    return {
        "ranked_movies": [],
        "fallback_message": "No movies found matching your query. Try different keywords.",
    }
