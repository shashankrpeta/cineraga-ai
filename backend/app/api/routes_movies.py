"""app/api/routes_movies.py — Movie search and detail endpoints."""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.schemas.recommend import MovieResult

router = APIRouter()


def _movie_to_result(movie) -> MovieResult:
    return MovieResult(
        movie_id=movie.id,
        title=movie.title,
        year=movie.year,
        language=movie.language,
        genres=movie.genres or [],
        overview=movie.overview,
        tmdb_rating=movie.tmdb_rating,
        poster_url=movie.poster_url,
        ott_platforms=movie.ott_platforms or [],
        score=0.0,
    )


@router.get("/movies/search", response_model=List[MovieResult])
def search_movies(
    title: Optional[str] = Query(None),
    language: Optional[str] = Query(None),
    genre: Optional[str] = Query(None),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
    rating_min: Optional[float] = Query(None),
    limit: int = Query(default=20, le=100),
    offset: int = Query(default=0),
    db: Session = Depends(get_db),
):
    movies = crud.search_movies(
        db,
        title=title,
        language=language,
        genre=genre,
        year_min=year_min,
        year_max=year_max,
        rating_min=rating_min,
        limit=limit,
        offset=offset,
    )
    return [_movie_to_result(m) for m in movies]


@router.get("/movies/{movie_id}", response_model=MovieResult)
def get_movie(movie_id: str, db: Session = Depends(get_db)):
    movie = crud.get_movie_by_id(db, movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")
    return _movie_to_result(movie)
