#!/usr/bin/env python3
"""scripts/seed_sample_movies.py — Load sample_movies.csv into the database."""
import sys, os, csv, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db.database import init_db, SessionLocal
from app.db import crud
from app.utils.logging import get_logger
from app.utils.text_cleaning import split_tags

logger = get_logger("seed_sample_movies")

CSV_PATH = os.path.join(os.path.dirname(__file__), "../../data/sample_movies.csv")


def main():
    init_db()
    db = SessionLocal()

    try:
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        logger.info(f"Loading {len(rows)} sample movies...")

        for row in rows:
            title = row.get("title", "").strip()
            if not title:
                continue

            genres = split_tags(row.get("genres", ""))
            themes = split_tags(row.get("themes", ""))
            mood_tags = split_tags(row.get("mood_tags", ""))
            ott = split_tags(row.get("ott_platforms", ""))

            rating = row.get("tmdb_rating", "").strip()
            year = row.get("year", "").strip()

            data = {
                "id": row.get("id") or str(uuid.uuid4()),
                "title": title,
                "original_title": row.get("original_title", title).strip(),
                "language": row.get("language", "te").strip(),
                "year": int(year) if year.isdigit() else None,
                "genres": genres,
                "overview": row.get("overview", "").strip(),
                "tmdb_rating": float(rating) if rating else None,
                "vote_count": int(row.get("vote_count", 0) or 0),
                "popularity": float(row.get("popularity", 0) or 0),
                "ott_platforms": ott,
                "themes": themes,
                "mood_tags": mood_tags,
                "family_friendly": row.get("family_friendly", "false").lower() == "true",
            }
            movie = crud.upsert_movie(db, data)
            logger.info(f"  Loaded: {movie.title} ({movie.year})")

        logger.info(f"Sample movies seeded. Total in DB: {crud.count_movies(db)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
