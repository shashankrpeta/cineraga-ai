#!/usr/bin/env python3
"""scripts/build_search_documents.py — Create rich text documents for every movie."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db.database import init_db, SessionLocal
from app.db import crud
from app.db.models import Movie, MovieCast
from app.utils.logging import get_logger

logger = get_logger("build_search_documents")

# Auto-derive mood tags from genres for movies that have no manual mood tags
GENRE_TO_MOOD = {
    "action":    ["action-packed", "mass", "energetic", "high-octane"],
    "comedy":    ["funny", "entertaining", "light-hearted", "laugh-out-loud"],
    "drama":     ["emotional", "touching", "intense", "moving"],
    "thriller":  ["suspenseful", "gripping", "edge-of-seat", "tense"],
    "horror":    ["scary", "dark", "frightening", "eerie"],
    "romance":   ["romantic", "feel-good", "heartwarming", "love story"],
    "sports":    ["inspiring", "motivational", "feel-good", "uplifting"],
    "family":    ["family-friendly", "heartwarming", "feel-good", "wholesome"],
    "crime":     ["dark", "gritty", "suspenseful", "intense"],
    "mystery":   ["mysterious", "intriguing", "suspenseful", "puzzling"],
    "adventure": ["adventurous", "exciting", "thrilling", "escapist"],
    "fantasy":   ["epic", "grand", "imaginative", "mythological"],
    "biography": ["inspiring", "real story", "emotional", "powerful"],
    "history":   ["period drama", "historical", "epic", "grand"],
    "music":     ["musical", "melodious", "feel-good", "entertaining"],
    "war":       ["intense", "patriotic", "emotional", "gritty"],
    "sci-fi":    ["futuristic", "mind-bending", "imaginative", "thrilling"],
}

# Genre synonym expansion — adds extra query-matching surface
GENRE_SYNONYMS = {
    "action":    "action fight stunt mass commercial blockbuster",
    "comedy":    "comedy funny humor laugh hilarious entertaining fun",
    "drama":     "drama emotional touching moving powerful story",
    "thriller":  "thriller suspense mystery twist crime shocking",
    "horror":    "horror scary ghost fear supernatural dark disturbing",
    "romance":   "romance love romantic relationship couple heart",
    "sports":    "sports cricket football game athlete player competition",
    "family":    "family father mother son daughter children heartwarming",
    "crime":     "crime murder investigation police detective gritty",
    "mystery":   "mystery detective investigation clue whodunit puzzle",
    "adventure": "adventure journey quest action exploration",
    "fantasy":   "fantasy mythology epic grand legend divine",
}

LANG_MAP = {
    "te": "Telugu", "hi": "Hindi", "ta": "Tamil",
    "ml": "Malayalam", "kn": "Kannada", "bn": "Bengali",
}


def derive_mood_tags(genres: list) -> list:
    moods = []
    for g in (genres or []):
        moods.extend(GENRE_TO_MOOD.get(g.lower(), []))
    return list(dict.fromkeys(moods))  # deduplicate, preserve order


def derive_genre_synonyms(genres: list) -> str:
    parts = []
    for g in (genres or []):
        syn = GENRE_SYNONYMS.get(g.lower())
        if syn:
            parts.append(syn)
    return " ".join(parts)


def build_document(movie: Movie, cast_rows: list) -> tuple[str, str]:
    genres_str = ", ".join(movie.genres or [])
    lang = LANG_MAP.get(movie.language or "", movie.language or "Indian")

    # Use stored mood tags, or auto-derive from genres
    mood_tags = movie.mood_tags or []
    if not mood_tags:
        mood_tags = derive_mood_tags(movie.genres)
    mood_str = ", ".join(mood_tags)

    # Themes from enrichment (TMDB keywords) or manual
    themes_str = ", ".join(movie.themes or [])

    ott_str = ", ".join(movie.ott_platforms or [])

    # Cast section
    cast_parts = []
    clue_parts = []
    actor_names = []

    for c in cast_rows:
        if not c.actor_name:
            continue
        actor_names.append(c.actor_name)

        desc = c.actor_name
        if c.character_name:
            desc += f" plays {c.character_name}"
        if c.role_description:
            desc += f", {c.role_description}"
        cast_parts.append(desc)

        # Build partial memory clues
        for tag in (c.context_tags or []):
            clue_parts.append(f"{c.actor_name} {tag} movie")
        if c.role_description:
            clue_parts.append(f"{c.actor_name} {c.role_description} movie")
        if c.character_name and c.role_description:
            clue_parts.append(f"{c.character_name} {c.role_description}")
        if c.character_name:
            clue_parts.append(f"{c.actor_name} as {c.character_name}")

    cast_str = ". ".join(cast_parts)
    clues_str = ". ".join(clue_parts)
    actors_list = ", ".join(actor_names)

    # Genre synonym expansion (boosts recall for genre-based queries)
    genre_synonyms = derive_genre_synonyms(movie.genres)

    # Assemble the full document
    parts = [
        f"{movie.title} is a {movie.year or ''} {lang} {genres_str} movie.",
    ]
    if movie.director:
        parts.append(f"Directed by {movie.director}.")
    if actors_list:
        parts.append(f"Starring {actors_list}.")
    if cast_str:
        parts.append(f"{cast_str}.")
    if movie.overview:
        parts.append(f"Plot: {movie.overview}")
    if themes_str:
        parts.append(f"Themes: {themes_str}.")
    if mood_str:
        parts.append(f"Mood: {mood_str}.")
    if genre_synonyms:
        parts.append(f"Tags: {genre_synonyms}.")
    if ott_str:
        parts.append(f"Available on: {ott_str}.")
    if clues_str:
        parts.append(f"Search clues: {clues_str}.")

    doc = " ".join(parts).strip()
    return doc, clues_str


def main():
    init_db()
    db = SessionLocal()

    try:
        movies = db.query(Movie).all()
        logger.info(f"Building search documents for {len(movies)} movies...")

        for movie in movies:
            cast_rows = db.query(MovieCast).filter(MovieCast.movie_id == movie.id).all()
            doc_text, clues = build_document(movie, cast_rows)
            crud.upsert_search_document(db, movie.id, doc_text, clues)

        logger.info(f"Search document build complete. {len(movies)} documents ready.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
