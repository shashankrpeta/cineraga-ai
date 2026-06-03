"""app/services/ranking_service.py — Multi-signal movie ranking engine.

Improvements:
- Partial genre match (case-insensitive, substring match)
- Mood tag scoring
- Viewing context scoring (family, friends, date night)
- OTT platform filtering
- Better actor preference scoring from memory
- Director preference scoring
- Recency bonus for latest_release queries
- Configurable weights
"""
from __future__ import annotations
from typing import Dict, List, Optional
import datetime

from app.utils.logging import get_logger

logger = get_logger(__name__)

# ── Configurable weights — must sum to 1.0 ───────────────────────────────────
WEIGHTS = {
    "semantic": 0.38,
    "cast_context": 0.25,
    "metadata": 0.15,
    "rating": 0.10,
    "user_preference": 0.08,
    "recency": 0.04,
}

CURRENT_YEAR = datetime.datetime.now().year


def normalize_score(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    if max_val <= min_val:
        return 0.5
    return max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))


def compute_rating_score(tmdb_rating: Optional[float],
                         imdb_rating: Optional[float] = None) -> float:
    rating = tmdb_rating or imdb_rating
    if not rating:
        return 0.5
    return normalize_score(rating, min_val=1.0, max_val=10.0)


def compute_recency_score(year: Optional[int]) -> float:
    if not year:
        return 0.3
    age = CURRENT_YEAR - year
    if age <= 0:
        return 1.0
    elif age <= 1:
        return 0.95
    elif age <= 2:
        return 0.85
    elif age <= 5:
        return 0.65
    elif age <= 10:
        return 0.45
    else:
        return max(0.1, 0.45 - (age - 10) * 0.02)


def _genre_match(movie_genres: List[str], wanted_genres: List[str]) -> bool:
    """Case-insensitive partial genre match."""
    movie_str = " ".join(g.lower() for g in movie_genres)
    for w in wanted_genres:
        if w.lower() in movie_str:
            return True
    return False


def compute_metadata_score(movie: Dict, filters: Dict) -> float:
    """Score how well movie metadata matches the requested filters."""
    if not filters:
        return 0.5

    hits = 0
    total = 0

    # Language match
    if filters.get("language"):
        total += 1
        if movie.get("language") in filters["language"]:
            hits += 1

    # Genre match
    if filters.get("genre"):
        total += 1
        if _genre_match(movie.get("genres") or [], filters["genre"]):
            hits += 1

    # Year range
    year = movie.get("year")
    if filters.get("year_min") and year:
        total += 1
        if year >= filters["year_min"]:
            hits += 1

    if filters.get("year_max") and year:
        total += 1
        if year <= filters["year_max"]:
            hits += 1

    # Rating
    if filters.get("rating_min"):
        total += 1
        rating = movie.get("tmdb_rating") or movie.get("imdb_rating") or 0
        if rating >= filters["rating_min"]:
            hits += 1

    # OTT platform
    if filters.get("ott_platform"):
        total += 1
        movie_ott = [p.lower() for p in (movie.get("ott_platforms") or [])]
        wanted_ott = [p.lower() for p in filters["ott_platform"]]
        if any(any(w in mo for w in wanted_ott) for mo in movie_ott):
            hits += 1

    return (hits / total) if total > 0 else 0.5


def compute_user_preference_score(movie: Dict, preferences: List[Dict]) -> float:
    """Score based on stored user preferences."""
    if not preferences:
        return 0.5

    score = 0.5
    movie_genres = [g.lower() for g in (movie.get("genres") or [])]
    movie_genres_str = " ".join(movie_genres)
    movie_lang = (movie.get("language") or "").lower()
    movie_id = movie.get("movie_id", "")

    for pref in preferences:
        ptype = pref.get("preference_type", "")
        pval = (pref.get("preference_value") or "").lower()

        # Hard disqualifiers
        if ptype == "exclude_genre" and pval in movie_genres_str:
            return 0.0

        if ptype == "disliked_movie" and pval == movie_id:
            return 0.0

        # Positive boosts
        if ptype == "prefer_language" and pval == movie_lang:
            score = min(1.0, score + 0.15)

        if ptype == "prefer_genre" and pval in movie_genres_str:
            score = min(1.0, score + 0.15)

        if ptype == "prefer_actor":
            # Check if this actor is in the movie (via matched_clues or overview)
            clues_str = " ".join(movie.get("matched_clues") or []).lower()
            overview = (movie.get("overview") or "").lower()
            if pval in clues_str or pval in overview:
                score = min(1.0, score + 0.10)

    return score


def compute_mood_score(movie: Dict, entities: Dict) -> float:
    """Score based on mood alignment."""
    moods = entities.get("moods") or []
    if not moods:
        return 0.5

    movie_tags = " ".join(
        (movie.get("mood_tags") or []) +
        (movie.get("themes") or []) +
        [movie.get("overview", "")]
    ).lower()

    mood_keyword_map = {
        "emotional": ["emotional", "touching", "moving", "heartwarming", "cry",
                      "father", "sacrifice", "inspiring"],
        "light": ["fun", "light", "comedy", "funny", "entertaining", "feel-good"],
        "dark": ["dark", "intense", "gritty", "raw", "disturbing"],
        "uplifting": ["inspiring", "motivating", "comeback", "victory", "triumph"],
        "nostalgic": ["classic", "old", "retro", "golden"],
    }

    score = 0.5
    for mood in moods:
        keywords = mood_keyword_map.get(mood, [])
        if any(kw in movie_tags for kw in keywords):
            score = min(1.0, score + 0.2)

    return score


def compute_viewing_context_score(movie: Dict, entities: Dict) -> float:
    """Score based on viewing context — family, friends, date night, solo."""
    context = entities.get("viewing_context")
    if not context:
        return 0.5

    genres = [g.lower() for g in (movie.get("genres") or [])]
    genres_str = " ".join(genres)
    overview = (movie.get("overview") or "").lower()
    combined = genres_str + " " + overview

    context_fit = {
        "family": {
            "good": ["family", "drama", "comedy", "animation"],
            "bad": ["horror", "adult", "violence", "gore"],
        },
        "friends": {
            "good": ["comedy", "action", "thriller", "entertainer"],
            "bad": [],
        },
        "date_night": {
            "good": ["romance", "drama", "musical"],
            "bad": ["horror", "war", "gore"],
        },
        "solo": {
            "good": [],  # anything works
            "bad": [],
        },
    }

    fit = context_fit.get(context, {"good": [], "bad": []})
    score = 0.5

    for g in fit["good"]:
        if g in combined:
            score = min(1.0, score + 0.15)

    for b in fit["bad"]:
        if b in combined:
            score = max(0.0, score - 0.25)

    return score


def _passes_hard_filters(movie: Dict, filters: Dict) -> bool:
    """Hard filters — movie is excluded if it fails any of these."""
    movie_genres = [g.lower() for g in (movie.get("genres") or [])]
    movie_genres_str = " ".join(movie_genres)

    # Must have at least one requested genre
    if filters.get("genre"):
        wanted = [g.lower() for g in filters["genre"]]
        if not any(w in movie_genres_str for w in wanted):
            return False

    # Must NOT have excluded genres
    if filters.get("exclude_genres"):
        excluded = [g.lower() for g in filters["exclude_genres"]]
        if any(ex in movie_genres_str for ex in excluded):
            return False

    # Year range
    year = movie.get("year")
    if filters.get("year_min") and year:
        if year < filters["year_min"]:
            return False

    if filters.get("year_max") and year:
        if year > filters["year_max"]:
            return False

    # Minimum rating
    if filters.get("rating_min"):
        rating = movie.get("tmdb_rating") or movie.get("imdb_rating") or 0
        if rating < filters["rating_min"]:
            return False

    return True


def rank_candidates(
    candidates: List[Dict],
    filters: Optional[Dict] = None,
    preferences: Optional[List[Dict]] = None,
    entities: Optional[Dict] = None,
    is_recency_query: bool = False,
    top_k: int = 5,
) -> List[Dict]:
    """
    Score and rank all candidate movies.
    Applies hard filters first, then scores the rest.
    """
    filters = filters or {}
    preferences = preferences or []
    entities = entities or {}

    # Adjust weights for recency queries
    weights = dict(WEIGHTS)
    if is_recency_query:
        weights["recency"] = 0.20
        weights["semantic"] = 0.28
        weights["metadata"] = 0.18

    scored = []
    for c in candidates:
        if not _passes_hard_filters(c, filters):
            continue

        sem = c.get("semantic_score", 0.0)
        cast = c.get("cast_context_score", 0.0)
        rating = compute_rating_score(c.get("tmdb_rating"), c.get("imdb_rating"))
        metadata = compute_metadata_score(c, filters)
        user_pref = compute_user_preference_score(c, preferences)
        recency = compute_recency_score(c.get("year")) if is_recency_query else 0.5
        mood = compute_mood_score(c, entities)
        viewing = compute_viewing_context_score(c, entities)

        # Blend mood and viewing into metadata score for cleaner weighting
        blended_metadata = (metadata * 0.5) + (mood * 0.3) + (viewing * 0.2)

        final = (
            weights["semantic"] * sem
            + weights["cast_context"] * cast
            + weights["metadata"] * blended_metadata
            + weights["rating"] * rating
            + weights["user_preference"] * user_pref
            + weights["recency"] * recency
        )

        c["score"] = round(final, 4)
        scored.append(c)

    # Sort by score descending
    scored.sort(key=lambda x: x["score"], reverse=True)

    # Deduplicate by movie_id keeping highest score
    seen = set()
    unique = []
    for m in scored:
        mid = m.get("movie_id") or m.get("id")
        if mid and mid not in seen:
            seen.add(mid)
            unique.append(m)

    return unique[:top_k]
