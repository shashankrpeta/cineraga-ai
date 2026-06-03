"""app/db/crud.py — All database read/write operations."""
from __future__ import annotations
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_, func, String

from app.db.models import (
    Movie, Person, MovieCast, MovieSearchDocument,
    UserPreference, UserFeedback, ConversationHistory,
)
from app.utils.text_cleaning import normalize


# ── Movies ────────────────────────────────────────────────────────────────────

def get_movie_by_id(db: Session, movie_id: str) -> Optional[Movie]:
    return db.query(Movie).filter(Movie.id == movie_id).first()


def get_movie_by_tmdb_id(db: Session, tmdb_id: int) -> Optional[Movie]:
    return db.query(Movie).filter(Movie.tmdb_id == tmdb_id).first()


def get_movie_by_title(db: Session, title: str) -> Optional[Movie]:
    return db.query(Movie).filter(
        func.lower(Movie.title) == normalize(title)
    ).first()


def upsert_movie(db: Session, data: Dict[str, Any]) -> Movie:
    movie = None
    if data.get("tmdb_id"):
        movie = get_movie_by_tmdb_id(db, data["tmdb_id"])
    if not movie and data.get("id"):
        movie = get_movie_by_id(db, data["id"])
    if not movie:
        movie = Movie()
        db.add(movie)
    for k, v in data.items():
        setattr(movie, k, v)
    db.commit()
    db.refresh(movie)
    return movie


def search_movies(
    db: Session,
    title: Optional[str] = None,
    language: Optional[str] = None,
    genre: Optional[str] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    rating_min: Optional[float] = None,
    order_by: str = "popularity",
    limit: int = 20,
    offset: int = 0,
) -> List[Movie]:
    q = db.query(Movie)
    if title:
        q = q.filter(Movie.title.ilike(f"%{title}%"))
    if language:
        q = q.filter(Movie.language == language)
    if year_min:
        q = q.filter(Movie.year >= year_min)
    if year_max:
        q = q.filter(Movie.year <= year_max)
    if rating_min:
        q = q.filter(Movie.tmdb_rating >= rating_min)
    order_col = Movie.year.desc() if order_by == "release_date" else Movie.popularity.desc()
    return q.order_by(order_col).offset(offset).limit(limit).all()


def get_movies_by_ids(db: Session, ids: List[str]) -> List[Movie]:
    return db.query(Movie).filter(Movie.id.in_(ids)).all()


def count_movies(db: Session) -> int:
    return db.query(func.count(Movie.id)).scalar()


# ── Cast ──────────────────────────────────────────────────────────────────────

def upsert_cast(db: Session, data: Dict[str, Any]) -> MovieCast:
    existing = db.query(MovieCast).filter(
        MovieCast.movie_id == data["movie_id"],
        func.lower(MovieCast.actor_name) == normalize(data.get("actor_name", "")),
    ).first()
    if existing:
        for k, v in data.items():
            setattr(existing, k, v)
        db.commit()
        db.refresh(existing)
        return existing
    cast = MovieCast(**data)
    db.add(cast)
    db.commit()
    db.refresh(cast)
    return cast


def search_cast_by_actor_and_context(
    db: Session,
    actor_name: Optional[str] = None,
    context_keywords: Optional[List[str]] = None,
    limit: int = 10,
) -> List[MovieCast]:
    q = db.query(MovieCast)
    filters = []
    if actor_name:
        filters.append(MovieCast.actor_name.ilike(f"%{actor_name}%"))
    if context_keywords:
        keyword_filters = []
        for kw in context_keywords:
            keyword_filters.append(MovieCast.role_description.ilike(f"%{kw}%"))
            keyword_filters.append(MovieCast.character_name.ilike(f"%{kw}%"))
            keyword_filters.append(MovieCast.scene_context.ilike(f"%{kw}%"))
        filters.append(or_(*keyword_filters))
    if filters:
        q = q.filter(and_(*filters))
    return q.limit(limit).all()


# ── Search documents ──────────────────────────────────────────────────────────

def upsert_search_document(db: Session, movie_id: str, document_text: str, clues: str = "") -> MovieSearchDocument:
    doc = db.query(MovieSearchDocument).filter(MovieSearchDocument.movie_id == movie_id).first()
    if doc:
        doc.document_text = document_text
        doc.partial_memory_clues = clues
        doc.embedded = False
    else:
        doc = MovieSearchDocument(
            movie_id=movie_id,
            document_text=document_text,
            partial_memory_clues=clues,
        )
        db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def get_unembedded_documents(db: Session) -> List[MovieSearchDocument]:
    return db.query(MovieSearchDocument).filter(MovieSearchDocument.embedded == False).all()


def mark_document_embedded(db: Session, doc_id: str) -> None:
    doc = db.query(MovieSearchDocument).filter(MovieSearchDocument.id == doc_id).first()
    if doc:
        doc.embedded = True
        db.commit()


def get_all_documents(db: Session) -> List[MovieSearchDocument]:
    return db.query(MovieSearchDocument).all()


# ── User preferences ──────────────────────────────────────────────────────────

def get_user_preferences(db: Session, user_id: str) -> List[UserPreference]:
    return db.query(UserPreference).filter(UserPreference.user_id == user_id).all()


def upsert_preference(db: Session, user_id: str, pref_type: str, pref_value: str, session_id: str = None) -> UserPreference:
    existing = db.query(UserPreference).filter(
        UserPreference.user_id == user_id,
        UserPreference.preference_type == pref_type,
        UserPreference.preference_value == pref_value,
    ).first()
    if existing:
        return existing
    pref = UserPreference(
        user_id=user_id,
        session_id=session_id,
        preference_type=pref_type,
        preference_value=pref_value,
    )
    db.add(pref)
    db.commit()
    db.refresh(pref)
    return pref


def delete_preference(db: Session, pref_id: str) -> None:
    pref = db.query(UserPreference).filter(UserPreference.id == pref_id).first()
    if pref:
        db.delete(pref)
        db.commit()


# ── Feedback ──────────────────────────────────────────────────────────────────

def create_feedback(db: Session, session_id: str, movie_id: str, feedback_type: str,
                    query: str = "", user_id: str = None) -> UserFeedback:
    fb = UserFeedback(
        session_id=session_id,
        user_id=user_id,
        movie_id=movie_id,
        query=query,
        feedback_type=feedback_type,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


# ── Conversation ──────────────────────────────────────────────────────────────

def append_conversation(db: Session, session_id: str, role: str, content: str,
                        user_id: str = None, metadata: dict = None) -> ConversationHistory:
    msg = ConversationHistory(
        session_id=session_id,
        user_id=user_id,
        role=role,
        content=content,
        extra=metadata or {},
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def search_movies_by_director(db: Session, director_name: str, limit: int = 20) -> List[Movie]:
    return (
        db.query(Movie)
        .filter(Movie.director.ilike(f"%{director_name}%"))
        .order_by(Movie.popularity.desc())
        .limit(limit)
        .all()
    )


def search_movies_by_genre_and_language(
    db: Session,
    genres: List[str],
    language: Optional[str] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    rating_min: Optional[float] = None,
    limit: int = 50,
) -> List[Movie]:
    """SQLite-side genre+language filter — guarantees good movies reach the ranker."""
    from sqlalchemy import or_, cast as sa_cast
    q = db.query(Movie)
    if language:
        q = q.filter(Movie.language == language)
    if year_min:
        q = q.filter(Movie.year >= year_min)
    if year_max:
        q = q.filter(Movie.year <= year_max)
    if rating_min:
        q = q.filter(Movie.tmdb_rating >= rating_min)
    # Filter by genre using JSON contains (works in SQLite via string search)
    if genres:
        genre_filters = [Movie.genres.cast(String).ilike(f"%{g}%") for g in genres]
        q = q.filter(or_(*genre_filters))
    return q.order_by(Movie.tmdb_rating.desc()).limit(limit).all()


def get_conversation_history(db: Session, session_id: str, limit: int = 10) -> List[ConversationHistory]:
    return (
        db.query(ConversationHistory)
        .filter(ConversationHistory.session_id == session_id)
        .order_by(ConversationHistory.created_at.asc())
        .limit(limit)
        .all()
    )
