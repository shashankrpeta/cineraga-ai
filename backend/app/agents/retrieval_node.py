"""app/agents/retrieval_node.py — All retrieval nodes.

Improvements:
- Added run_actor_filmography: direct DB lookup for all movies by an actor
- Added run_director_search: direct DB lookup for all movies by a director
- Better cast_context_search: searches by role description, context tags, scene context
- Memory retrieval now uses session_id as fallback user_id
- Memory update now handles liked genres/actors too (not just dislikes)
- Semantic search fetches more candidates for better filter coverage
"""
from __future__ import annotations
from typing import Dict, List, Optional

from app.utils.logging import get_logger

logger = get_logger(__name__)


def _movie_to_dict(movie, cast_score: float = 0.0, semantic_score: float = 0.0,
                   matched_clues: List[str] = None) -> Dict:
    """Convert a Movie ORM object to a plain dict for agent state."""
    genres = []
    if hasattr(movie, "genres") and movie.genres:
        if isinstance(movie.genres, list):
            genres = [g if isinstance(g, str) else g.name for g in movie.genres]

    ott = []
    if hasattr(movie, "ott_platforms") and movie.ott_platforms:
        ott = movie.ott_platforms if isinstance(movie.ott_platforms, list) else []

    return {
        "movie_id": movie.id,
        "title": movie.title,
        "year": movie.year,
        "language": movie.language,
        "genres": genres,
        "overview": getattr(movie, "overview", "") or "",
        "tmdb_rating": getattr(movie, "tmdb_rating", None),
        "imdb_rating": getattr(movie, "imdb_rating", None),
        "poster_url": getattr(movie, "poster_url", None),
        "ott_platforms": ott,
        "themes": getattr(movie, "themes", []) or [],
        "mood_tags": getattr(movie, "mood_tags", []) or [],
        "semantic_score": semantic_score,
        "cast_context_score": cast_score,
        "matched_clues": matched_clues or [],
    }


# ── Semantic search ────────────────────────────────────────────────────────────

def run_semantic_search(state: Dict) -> Dict:
    """Vector search using ChromaDB. Uses expanded query if available."""
    from app.services.embedding_service import get_embedding_service
    from app.services.vector_service import get_vector_service
    from app.db.database import SessionLocal
    from app.db import crud

    # Prefer LLM-expanded query for richer semantic matches
    query = state.get("expanded_query") or state["query"]
    top_k_fetch = max(state.get("top_k", 5) * 16, 80)
    filters = state.get("filters") or {}
    entities = state.get("extracted_entities") or {}

    try:
        emb = get_embedding_service()
        vec = get_vector_service()

        # Enrich query with mood and viewing context for better embedding
        enriched = query
        moods = entities.get("moods", [])
        viewing = entities.get("viewing_context")
        if moods:
            enriched += " " + " ".join(moods)
        if viewing:
            enriched += f" {viewing} viewing"

        query_vec = emb.embed_one(enriched)

        # Build ChromaDB where filter (language only — genres filtered post-retrieval)
        chroma_where = None
        if filters.get("language"):
            langs = filters["language"]
            if len(langs) == 1:
                chroma_where = {"language": langs[0]}
            elif len(langs) > 1:
                chroma_where = {"$or": [{"language": l} for l in langs]}

        results = vec.search(query_vec, n_results=top_k_fetch, where=chroma_where)

        if not results:
            logger.warning("[SemanticSearch] ChromaDB returned 0 results.")
            return {"semantic_candidates": []}

        db = SessionLocal()
        try:
            movie_ids = [r["id"] for r in results]
            movies = crud.get_movies_by_ids(db, movie_ids)
            movie_map = {m.id: m for m in movies}

            candidates = []
            for r in results:
                movie = movie_map.get(r["id"])
                if movie:
                    c = _movie_to_dict(movie, semantic_score=r.get("similarity", 0))
                    candidates.append(c)
        finally:
            db.close()

        # ── SQLite genre+language fallback ────────────────────────────────────
        # Guarantees genre-matching movies reach the ranker even if ChromaDB
        # approximate search misses them. Computes real similarity from ChromaDB.
        if filters.get("genre"):
            db2 = SessionLocal()
            try:
                genre_movies = crud.search_movies_by_genre_and_language(
                    db2,
                    genres=filters["genre"],
                    language=filters.get("language", [None])[0] if filters.get("language") else None,
                    year_min=filters.get("year_min"),
                    year_max=filters.get("year_max"),
                    rating_min=filters.get("rating_min"),
                    limit=40,
                )
                existing_ids = {c["movie_id"] for c in candidates}
                new_ids = [m.id for m in genre_movies if m.id not in existing_ids]

                # Fetch actual similarity scores from ChromaDB for the new movies
                sim_map = {}
                if new_ids and query_vec:
                    try:
                        chroma_get = vec.collection.get(ids=new_ids, include=["embeddings"])
                        import numpy as np
                        q = np.array(query_vec)
                        for mid, emb_vec in zip(chroma_get["ids"], chroma_get.get("embeddings") or []):
                            if emb_vec:
                                v = np.array(emb_vec)
                                sim_map[mid] = float(np.dot(q, v))
                    except Exception:
                        pass

                added = 0
                for m in genre_movies:
                    if m.id not in existing_ids:
                        sim = sim_map.get(m.id, 0.45)
                        # Quality boost: high-rated movies that ChromaDB missed
                        # deserve a floor that reflects their known quality
                        rating = m.tmdb_rating or 0
                        if rating >= 8.0:
                            sim = max(sim, 0.56)
                        elif rating >= 7.5:
                            sim = max(sim, 0.50)
                        elif rating >= 7.0:
                            sim = max(sim, 0.46)
                        candidates.append(_movie_to_dict(m, semantic_score=sim))
                        added += 1
                logger.info(f"[SemanticSearch] +{added} SQLite genre fallback. Total={len(candidates)}")
            finally:
                db2.close()

        logger.info(f"[SemanticSearch] {len(candidates)} candidates.")
        return {"semantic_candidates": candidates}

    except Exception as e:
        logger.error(f"[SemanticSearch] Error: {e}")
        return {"semantic_candidates": [], "errors": [str(e)]}


# ── Cast context search ────────────────────────────────────────────────────────

def run_cast_context_search(state: Dict) -> Dict:
    """
    Find movies by actor name + role/character/context description.
    Core feature: "Sathyaraj cricket coach" → Jersey
    Also handles: actor filmography when intent is actor_filmography
    """
    from app.db.database import SessionLocal
    from app.db import crud

    entities = state.get("extracted_entities") or {}
    intent = state.get("intent", "recommendation")
    actors = entities.get("actors") or []
    directors = entities.get("directors") or []
    role_context = entities.get("role_context") or []
    query = state.get("query", "")
    filters = state.get("filters") or {}

    # For actor_filmography: direct DB lookup, no context needed
    if intent == "actor_filmography" and actors:
        return _run_actor_filmography(actors, filters)

    # For director_search: direct DB lookup by director
    if intent == "director_search" and directors:
        return _run_director_search(directors, filters)

    # Extract keywords from query for context matching
    stop_words = {"a", "an", "the", "in", "on", "at", "to", "for", "of", "and",
                  "or", "but", "is", "are", "was", "were", "be", "been", "being",
                  "have", "has", "had", "do", "does", "did", "will", "would",
                  "could", "should", "may", "might", "can", "movie", "film",
                  "show", "series", "watch", "suggest", "recommend", "find"}
    keywords = [w for w in query.lower().split()
                if len(w) > 3 and w not in stop_words]

    if not actors and not role_context and not keywords:
        return {"cast_context_candidates": []}

    db = SessionLocal()
    try:
        all_cast_hits = []
        seen_movie_ids = set()

        # Search by each actor with context
        for actor in (actors if actors else [None]):
            hits = crud.search_cast_by_actor_and_context(
                db,
                actor_name=actor,
                context_keywords=role_context if role_context else keywords,
                limit=20,
            )
            for h in hits:
                if h.movie_id not in seen_movie_ids:
                    seen_movie_ids.add(h.movie_id)
                    all_cast_hits.append(h)

        # If no hits, try broader keyword-only fallback
        if not all_cast_hits and keywords:
            hits = crud.search_cast_by_actor_and_context(
                db, actor_name=None,
                context_keywords=keywords, limit=15
            )
            for h in hits:
                if h.movie_id not in seen_movie_ids:
                    seen_movie_ids.add(h.movie_id)
                    all_cast_hits.append(h)

        if not all_cast_hits:
            return {"cast_context_candidates": []}

        movie_ids = list({c.movie_id for c in all_cast_hits})
        movies = crud.get_movies_by_ids(db, movie_ids)
        movie_map = {m.id: m for m in movies}

        candidates = []
        for cast_hit in all_cast_hits:
            movie = movie_map.get(cast_hit.movie_id)
            if not movie:
                continue

            # Build matched clues list
            clues = []
            if cast_hit.actor_name:
                clues.append(cast_hit.actor_name)
            if cast_hit.character_name:
                clues.append(cast_hit.character_name)
            if cast_hit.role_description:
                clues.append(cast_hit.role_description)

            # Score based on match quality
            cast_score = 0.6
            if actors and cast_hit.actor_name:
                if any(a.lower() in cast_hit.actor_name.lower() for a in actors):
                    cast_score += 0.25
            if role_context:
                role_text = (
                    (cast_hit.role_description or "") + " " +
                    (cast_hit.character_name or "") + " " +
                    str(cast_hit.context_tags or "")
                ).lower()
                if any(r.lower() in role_text for r in role_context):
                    cast_score += 0.15

            c = _movie_to_dict(movie, cast_score=min(cast_score, 1.0),
                               matched_clues=clues)
            candidates.append(c)

        logger.info(f"[CastContextSearch] {len(candidates)} candidates.")
        return {"cast_context_candidates": candidates}

    except Exception as e:
        logger.error(f"[CastContextSearch] Error: {e}")
        return {"cast_context_candidates": [], "errors": [str(e)]}
    finally:
        db.close()


def _run_actor_filmography(actors: List[str], filters: Dict) -> Dict:
    """Return ALL movies starring the given actors — direct DB query."""
    from app.db.database import SessionLocal
    from app.db import crud

    db = SessionLocal()
    try:
        all_movies = []
        seen_ids = set()

        for actor in actors:
            # Search cast table for this actor
            cast_rows = crud.search_cast_by_actor_and_context(
                db, actor_name=actor, context_keywords=[], limit=100
            )
            movie_ids = [c.movie_id for c in cast_rows if c.movie_id not in seen_ids]
            seen_ids.update(movie_ids)

            if movie_ids:
                movies = crud.get_movies_by_ids(db, movie_ids)
                for m in movies:
                    c = _movie_to_dict(m, cast_score=1.0, semantic_score=0.8)
                    c["matched_clues"] = [actor]
                    all_movies.append(c)

        # Sort by year descending (latest first)
        all_movies.sort(key=lambda x: x.get("year") or 0, reverse=True)

        logger.info(f"[ActorFilmography] Found {len(all_movies)} movies for {actors}.")
        return {"cast_context_candidates": all_movies}

    except Exception as e:
        logger.error(f"[ActorFilmography] Error: {e}")
        return {"cast_context_candidates": [], "errors": [str(e)]}
    finally:
        db.close()


def _run_director_search(directors: List[str], filters: Dict) -> Dict:
    """Return all movies directed by the given directors."""
    from app.db.database import SessionLocal
    from app.db import crud

    db = SessionLocal()
    try:
        all_movies = []
        seen_ids = set()

        for director in directors:
            movies = crud.search_movies_by_director(db, director_name=director, limit=50)
            for m in movies:
                if m.id not in seen_ids:
                    seen_ids.add(m.id)
                    c = _movie_to_dict(m, cast_score=0.9, semantic_score=0.8)
                    c["matched_clues"] = [f"Directed by {director}"]
                    all_movies.append(c)

        all_movies.sort(key=lambda x: x.get("year") or 0, reverse=True)
        logger.info(f"[DirectorSearch] Found {len(all_movies)} movies for {directors}.")
        return {"cast_context_candidates": all_movies}

    except Exception as e:
        logger.error(f"[DirectorSearch] Error: {e}")
        return {"cast_context_candidates": [], "errors": [str(e)]}
    finally:
        db.close()


# ── Latest movies ──────────────────────────────────────────────────────────────

def run_latest_movies(state: Dict) -> Dict:
    """Fetch latest releases sorted by release date."""
    from app.db.database import SessionLocal
    from app.db import crud

    filters = state.get("filters") or {}
    db = SessionLocal()
    try:
        lang = None
        if filters.get("language"):
            lang = filters["language"][0]

        movies = crud.search_movies(
            db,
            language=lang,
            year_min=filters.get("year_min", 2023),
            year_max=filters.get("year_max"),
            rating_min=filters.get("rating_min"),
            order_by="release_date",
            limit=30,
        )
        candidates = [_movie_to_dict(m, semantic_score=0.75) for m in movies]
        logger.info(f"[LatestMovies] {len(candidates)} found.")
        return {"semantic_candidates": candidates}
    except Exception as e:
        logger.error(f"[LatestMovies] Error: {e}")
        return {"semantic_candidates": [], "errors": [str(e)]}
    finally:
        db.close()


# ── Memory retrieval ───────────────────────────────────────────────────────────

def run_memory_retrieval(state: Dict) -> Dict:
    """Load user preferences. Uses session_id as user identifier."""
    user_id = state.get("user_id") or state.get("session_id")
    if not user_id:
        return {"memory_preferences": []}

    from app.db.database import SessionLocal
    from app.db import crud

    db = SessionLocal()
    try:
        prefs = crud.get_user_preferences(db, user_id)
        pref_dicts = [
            {
                "preference_type": p.preference_type,
                "preference_value": p.preference_value,
            }
            for p in prefs
        ]
        logger.info(f"[MemoryRetrieval] {len(pref_dicts)} preferences for user={user_id[:8]}")
        return {"memory_preferences": pref_dicts}
    except Exception as e:
        logger.error(f"[MemoryRetrieval] Error: {e}")
        return {"memory_preferences": [], "errors": [str(e)]}
    finally:
        db.close()


# ── Memory update ──────────────────────────────────────────────────────────────

def run_memory_update(state: Dict) -> Dict:
    """Persist preference updates from this query."""
    intent = state.get("intent")
    entities = state.get("extracted_entities") or {}
    query = state.get("query", "")
    user_id = state.get("user_id") or state.get("session_id", "anonymous")

    exclude_genres = entities.get("exclude_genres") or []
    actors = entities.get("actors") or []
    q = query.lower()

    # Detect liked actors from query like "I love Nani movies"
    liked_actors = []
    if any(w in q for w in ["love", "like", "enjoy", "prefer", "fan of"]):
        liked_actors = actors

    # Detect liked genres
    liked_genres = []
    if any(w in q for w in ["love", "like", "enjoy", "prefer"]):
        liked_genres = entities.get("genres", [])

    # Nothing to save
    if not exclude_genres and not liked_actors and not liked_genres and intent != "preference_update":
        return {}

    from app.db.database import SessionLocal
    from app.db import crud

    db = SessionLocal()
    try:
        for genre in exclude_genres:
            crud.upsert_preference(db, user_id, "exclude_genre", genre, query)
            logger.info(f"[MemoryUpdate] Saved exclude_genre={genre}")

        for actor in liked_actors:
            crud.upsert_preference(db, user_id, "prefer_actor", actor, query)
            logger.info(f"[MemoryUpdate] Saved prefer_actor={actor}")

        for genre in liked_genres:
            crud.upsert_preference(db, user_id, "prefer_genre", genre, query)
            logger.info(f"[MemoryUpdate] Saved prefer_genre={genre}")

    except Exception as e:
        logger.error(f"[MemoryUpdate] Error: {e}")
    finally:
        db.close()

    return {}
