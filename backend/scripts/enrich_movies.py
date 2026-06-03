#!/usr/bin/env python3
"""scripts/enrich_movies.py — Fetch cast + keywords from TMDB for movies already in DB.

Run this once after ingest_tmdb to enrich all TMDB movies with actor names and theme keywords.
Safe to re-run — skips movies that already have cast entries.

Usage:
    python scripts/enrich_movies.py
    python scripts/enrich_movies.py --force   # re-fetch even if cast exists
    python scripts/enrich_movies.py --limit 100  # enrich only first N movies
"""
import sys, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import requests
from app.db.database import init_db, SessionLocal
from app.db import crud
from app.db.models import Movie, MovieCast
from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger("enrich_movies")

TMDB_BASE = "https://api.themoviedb.org/3"


def tmdb_get(path: str, api_key: str, params: dict = None) -> dict:
    p = {"api_key": api_key}
    if params:
        p.update(params)
    r = requests.get(f"{TMDB_BASE}{path}", params=p, timeout=15)
    r.raise_for_status()
    return r.json()


def fetch_cast_and_director(tmdb_id: int, api_key: str) -> tuple[list[dict], str | None]:
    """Return (top 6 cast members, director name)."""
    try:
        data = tmdb_get(f"/movie/{tmdb_id}/credits", api_key)
        cast = [
            {
                "actor_name": c.get("name", ""),
                "character_name": c.get("character", ""),
                "order": c.get("order", 0),
            }
            for c in data.get("cast", [])[:6]
            if c.get("name")
        ]
        director = next(
            (p["name"] for p in data.get("crew", []) if p.get("job") == "Director"),
            None,
        )
        return cast, director
    except Exception as e:
        logger.debug(f"Credits fetch failed tmdb_id={tmdb_id}: {e}")
        return [], None


def fetch_keywords(tmdb_id: int, api_key: str) -> list[str]:
    """Return keyword strings for the movie."""
    try:
        data = tmdb_get(f"/movie/{tmdb_id}/keywords", api_key)
        return [k["name"] for k in data.get("keywords", [])[:15]]
    except Exception as e:
        logger.debug(f"Keywords fetch failed tmdb_id={tmdb_id}: {e}")
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-enrich even if cast already exists")
    parser.add_argument("--limit", type=int, default=0, help="Max movies to enrich (0 = all)")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.tmdb_api_key:
        logger.error("TMDB_API_KEY not set in .env")
        sys.exit(1)

    init_db()
    db = SessionLocal()

    try:
        # Get movies that have a tmdb_id
        movies = db.query(Movie).filter(Movie.tmdb_id.isnot(None)).all()
        logger.info(f"Found {len(movies)} TMDB movies to enrich.")

        if args.limit:
            movies = movies[:args.limit]
            logger.info(f"Limiting to {args.limit} movies.")

        enriched = 0
        skipped = 0

        for i, movie in enumerate(movies):
            # Skip if already has cast entries and not forced
            if not args.force:
                existing = db.query(MovieCast).filter(MovieCast.movie_id == movie.id).first()
                if existing:
                    skipped += 1
                    continue

            # Fetch cast + director
            cast_list, director = fetch_cast_and_director(movie.tmdb_id, settings.tmdb_api_key)
            if director:
                movie.director = director
                db.commit()
            for c in cast_list:
                crud.upsert_cast(db, {
                    "movie_id": movie.id,
                    "actor_name": c["actor_name"],
                    "character_name": c["character_name"],
                    "order": c["order"],
                })

            # Fetch keywords → store as themes
            keywords = fetch_keywords(movie.tmdb_id, settings.tmdb_api_key)
            if keywords:
                movie.themes = keywords
                db.commit()

            enriched += 1

            if enriched % 50 == 0:
                logger.info(f"  Enriched {enriched}/{len(movies)} movies...")

            # Respect TMDB rate limit: ~40 req/s, we're doing 2 per movie
            time.sleep(0.08)

        logger.info(f"Enrichment complete. Enriched: {enriched}, Skipped (already had cast): {skipped}")
        logger.info("Now run: make build-docs && make embed")

    finally:
        db.close()


if __name__ == "__main__":
    main()
