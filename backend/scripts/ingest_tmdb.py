#!/usr/bin/env python3
"""scripts/ingest_tmdb.py — Fetch movies from TMDB API and store in DB.

Usage:
    python scripts/ingest_tmdb.py --languages te hi --start-year 2020 --end-year 2026
    python scripts/ingest_tmdb.py --languages te hi --start-year 2020 --end-year 2026 --max-pages 5
"""
import sys, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import requests
from app.db.database import init_db, SessionLocal
from app.db import crud
from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger("ingest_tmdb")

TMDB_BASE = "https://api.themoviedb.org/3"
LANGUAGE_CODES = {"te": 5543, "hi": 5545, "ta": 5551, "ml": 5553, "kn": 5549, "bn": 5557}
GENRE_MAP = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
    878: "Sci-Fi", 10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western",
}


def tmdb_get(path: str, params: dict, api_key: str) -> dict:
    params["api_key"] = api_key
    r = requests.get(f"{TMDB_BASE}{path}", params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def fetch_cast_and_keywords(tmdb_id: int, api_key: str) -> tuple[list, list]:
    """Return (cast_list, keyword_list) for a movie. Returns empty lists on failure."""
    cast, keywords = [], []
    try:
        data = tmdb_get(f"/movie/{tmdb_id}/credits", {}, api_key)
        cast = [
            {"actor_name": c["name"], "character_name": c.get("character", ""), "order": c.get("order", 0)}
            for c in data.get("cast", [])[:6] if c.get("name")
        ]
    except Exception:
        pass
    try:
        data = tmdb_get(f"/movie/{tmdb_id}/keywords", {}, api_key)
        keywords = [k["name"] for k in data.get("keywords", [])[:15]]
    except Exception:
        pass
    return cast, keywords


def fetch_movies(api_key: str, language: str, start_year: int, end_year: int, max_pages: int) -> list:
    with_original_language = language
    all_movies = []
    for year in range(start_year, end_year + 1):
        page = 1
        while page <= max_pages:
            try:
                data = tmdb_get("/discover/movie", {
                    "with_original_language": with_original_language,
                    "primary_release_year": year,
                    "sort_by": "popularity.desc",
                    "page": page,
                }, api_key)
            except Exception as e:
                logger.warning(f"TMDB error year={year} page={page}: {e}")
                break
            results = data.get("results", [])
            if not results:
                break
            all_movies.extend(results)
            if page >= data.get("total_pages", 1):
                break
            page += 1
            time.sleep(0.25)
        logger.info(f"  {language.upper()} {year}: {len(all_movies)} movies so far")
    return all_movies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", default=["te"])
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--max-pages", type=int, default=10)
    args = parser.parse_args()

    settings = get_settings()
    if not settings.tmdb_api_key:
        logger.error("TMDB_API_KEY not set in .env — cannot fetch from TMDB.")
        sys.exit(1)

    init_db()
    db = SessionLocal()

    try:
        total = 0
        for lang in args.languages:
            logger.info(f"Fetching {lang.upper()} movies {args.start_year}–{args.end_year}...")
            movies = fetch_movies(settings.tmdb_api_key, lang, args.start_year, args.end_year, args.max_pages)
            for m in movies:
                genre_names = [GENRE_MAP.get(g, str(g)) for g in (m.get("genre_ids") or [])]
                release = m.get("release_date") or ""
                year = int(release[:4]) if release and release[:4].isdigit() else None
                data = {
                    "tmdb_id": m["id"],
                    "title": m.get("title") or m.get("original_title") or "Unknown",
                    "original_title": m.get("original_title"),
                    "language": lang,
                    "year": year,
                    "release_date": release,
                    "genres": genre_names,
                    "overview": m.get("overview", ""),
                    "tmdb_rating": m.get("vote_average"),
                    "vote_count": m.get("vote_count", 0),
                    "popularity": m.get("popularity", 0.0),
                    "poster_path": m.get("poster_path"),
                    "backdrop_path": m.get("backdrop_path"),
                }
                movie = crud.upsert_movie(db, data)

                # Enrich with cast + keywords
                cast_list, keywords = fetch_cast_and_keywords(m["id"], settings.tmdb_api_key)
                for c in cast_list:
                    crud.upsert_cast(db, {"movie_id": movie.id, **c})
                if keywords:
                    movie.themes = keywords
                    db.commit()

                total += 1
                time.sleep(0.08)  # stay within TMDB rate limit

            logger.info(f"  Saved {len(movies)} {lang.upper()} movies with cast+keywords.")
        logger.info(f"TMDB ingestion complete. Total upserted: {total}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
