"""app/agents/rag_node.py — Build RAG context from ranked movies for LLM.

Improvements:
- Includes mood tags and themes in context
- Includes matched clues in context for better LLM explanations
- Intent-aware context format
- Viewing context included
"""
from __future__ import annotations
from typing import Dict, List

from app.utils.logging import get_logger

logger = get_logger(__name__)


def run_rag(state: Dict) -> Dict:
    ranked = state.get("ranked_movies") or []
    query = state.get("query", "")
    intent = state.get("intent", "recommendation")
    entities = state.get("extracted_entities") or {}

    if not ranked:
        return {"rag_context": "No movies found matching the query."}

    lines = [
        f"User query: {query}",
        f"Intent: {intent}",
    ]

    # Add context clues
    if entities.get("actors"):
        lines.append(f"Actors mentioned: {', '.join(entities['actors'])}")
    if entities.get("moods"):
        lines.append(f"Mood requested: {', '.join(entities['moods'])}")
    if entities.get("viewing_context"):
        lines.append(f"Viewing context: {entities['viewing_context']}")
    if entities.get("reference_movie"):
        lines.append(f"Reference movie: {entities['reference_movie']}")

    lines.append("\nMatched movies:")

    for i, m in enumerate(ranked, 1):
        genres = ", ".join(m.get("genres") or [])
        rating = ""
        if m.get("tmdb_rating"):
            rating = f"TMDB: {m['tmdb_rating']:.1f}"
        elif m.get("imdb_rating"):
            rating = f"IMDb: {m['imdb_rating']:.1f}"
        ott = ", ".join(m.get("ott_platforms") or [])
        clues = ", ".join(m.get("matched_clues") or [])
        moods = ", ".join(m.get("mood_tags") or [])
        themes = ", ".join(m.get("themes") or [])

        line = (
            f"{i}. {m.get('title', 'Unknown')} ({m.get('year', '?')}) "
            f"[{(m.get('language') or '').upper()}]"
        )
        if genres:
            line += f" | Genres: {genres}"
        if rating:
            line += f" | {rating}"
        if ott:
            line += f" | OTT: {ott}"
        if clues:
            line += f" | Matched clues: {clues}"
        lines.append(line)

        if m.get("overview"):
            lines.append(f"   Overview: {m['overview'][:200]}")
        if moods or themes:
            lines.append(f"   Themes/mood: {', '.join([moods, themes]) if moods and themes else moods or themes}")
        lines.append("")

    context = "\n".join(lines)
    return {"rag_context": context}
