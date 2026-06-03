#!/usr/bin/env python3
"""scripts/seed_manual_context.py — Load actor/role context CSV into the database."""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db.database import init_db, SessionLocal
from app.db import crud
from app.utils.logging import get_logger
from app.utils.text_cleaning import split_tags

logger = get_logger("seed_manual_context")

CSV_PATH = os.path.join(os.path.dirname(__file__), "../../data/manual/actor_role_context.csv")


def main():
    init_db()
    db = SessionLocal()

    try:
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        logger.info(f"Loading {len(rows)} cast context rows...")

        for row in rows:
            movie_title = row.get("movie_title", "").strip()
            if not movie_title:
                continue

            # Find movie by title
            movie = crud.get_movie_by_title(db, movie_title)
            if not movie:
                logger.warning(f"Movie not found in DB: '{movie_title}' — skipping. Run seed_sample_movies first.")
                continue

            tags = split_tags(row.get("context_tags", ""))
            data = {
                "movie_id": movie.id,
                "actor_name": row.get("actor_name", "").strip(),
                "character_name": row.get("character_name", "").strip(),
                "role_description": row.get("role_description", "").strip(),
                "context_tags": tags,
                "relationship_context": row.get("relationship_context", "").strip(),
                "scene_context": row.get("scene_context", "").strip(),
                "order": int(row.get("order", 0) or 0),
            }
            crud.upsert_cast(db, data)
            logger.info(f"  Seeded: {movie_title} — {data['actor_name']} as {data['character_name']}")

        logger.info("Manual context seeding complete.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
