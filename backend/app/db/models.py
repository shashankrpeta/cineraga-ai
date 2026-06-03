"""app/db/models.py — SQLAlchemy ORM models."""
import uuid
from datetime import datetime
from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, String, Text, JSON,
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


class Movie(Base):
    __tablename__ = "movies"

    id = Column(String, primary_key=True, default=_uuid)
    tmdb_id = Column(Integer, unique=True, nullable=True, index=True)
    title = Column(String, nullable=False, index=True)
    original_title = Column(String, nullable=True)
    language = Column(String(10), nullable=True, index=True)   # "te", "hi", etc.
    year = Column(Integer, nullable=True, index=True)
    release_date = Column(String, nullable=True)
    genres = Column(JSON, default=list)          # ["Thriller", "Drama"]
    overview = Column(Text, nullable=True)
    tmdb_rating = Column(Float, nullable=True)
    vote_count = Column(Integer, default=0)
    popularity = Column(Float, default=0.0)
    poster_path = Column(String, nullable=True)
    backdrop_path = Column(String, nullable=True)
    runtime = Column(Integer, nullable=True)      # minutes
    status = Column(String, default="Released")
    ott_platforms = Column(JSON, default=list)    # ["Netflix", "Aha"]
    director = Column(String, nullable=True, index=True)
    themes = Column(JSON, default=list)
    mood_tags = Column(JSON, default=list)
    family_friendly = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    cast = relationship("MovieCast", back_populates="movie", cascade="all, delete-orphan")
    search_documents = relationship("MovieSearchDocument", back_populates="movie", cascade="all, delete-orphan")

    @property
    def poster_url(self) -> str | None:
        if self.poster_path:
            return f"https://image.tmdb.org/t/p/w300{self.poster_path}"
        return None


class Person(Base):
    __tablename__ = "people"

    id = Column(String, primary_key=True, default=_uuid)
    tmdb_id = Column(Integer, unique=True, nullable=True, index=True)
    name = Column(String, nullable=False, index=True)
    known_for = Column(String, nullable=True)
    profile_path = Column(String, nullable=True)

    cast_entries = relationship("MovieCast", back_populates="person")


class MovieCast(Base):
    __tablename__ = "movie_cast"

    id = Column(String, primary_key=True, default=_uuid)
    movie_id = Column(String, ForeignKey("movies.id"), nullable=False, index=True)
    person_id = Column(String, ForeignKey("people.id"), nullable=True)
    actor_name = Column(String, nullable=False, index=True)
    character_name = Column(String, nullable=True)
    role_description = Column(Text, nullable=True)
    context_tags = Column(JSON, default=list)      # ["cricket", "coach", "mentor"]
    relationship_context = Column(String, nullable=True)  # "mentor to protagonist"
    scene_context = Column(Text, nullable=True)
    order = Column(Integer, default=0)             # billing order

    movie = relationship("Movie", back_populates="cast")
    person = relationship("Person", back_populates="cast_entries")


class MovieSearchDocument(Base):
    __tablename__ = "movie_search_documents"

    id = Column(String, primary_key=True, default=_uuid)
    movie_id = Column(String, ForeignKey("movies.id"), nullable=False, unique=True, index=True)
    document_text = Column(Text, nullable=False)   # Rich text for embedding
    partial_memory_clues = Column(Text, nullable=True)
    embedded = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    movie = relationship("Movie", back_populates="search_documents")


class UserPreference(Base):
    __tablename__ = "user_preferences"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=True)
    preference_type = Column(String, nullable=False)  # "exclude_genre", "prefer_language", etc.
    preference_value = Column(String, nullable=False)
    confidence = Column(Float, default=1.0)
    created_at = Column(DateTime, default=datetime.utcnow)


class UserFeedback(Base):
    __tablename__ = "user_feedback"

    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True)
    movie_id = Column(String, ForeignKey("movies.id"), nullable=True)
    query = Column(Text, nullable=True)
    feedback_type = Column(String, nullable=False)  # "like", "dislike", "already_watched", "saved"
    created_at = Column(DateTime, default=datetime.utcnow)


class ConversationHistory(Base):
    __tablename__ = "conversation_history"

    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True)
    role = Column(String, nullable=False)   # "user" | "assistant"
    content = Column(Text, nullable=False)
    extra = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
