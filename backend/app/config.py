"""app/config.py — All settings loaded from environment variables."""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Walk up from this file to find the project root .env
_here = Path(__file__).resolve()
_env_file = next(
    (str(p / ".env") for p in [_here.parent, _here.parent.parent, _here.parent.parent.parent]
     if (p / ".env").exists()),
    ".env",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_env_file, env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "sqlite:///./cineraga.db"

    # Vector DB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "movie_documents"
    vector_db_provider: str = "chroma"  # "chroma" | "qdrant"
    qdrant_url: str = "http://localhost:6333"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM
    llm_provider: str = "none"  # "anthropic" | "openai" | "none"
    use_llm: bool = False
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # TMDB
    tmdb_api_key: Optional[str] = None

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    backend_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:8501,http://localhost:3000"

    # Logging
    log_level: str = "INFO"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_llm_enabled(self) -> bool:
        if not self.use_llm:
            return False
        if self.llm_provider == "anthropic" and self.anthropic_api_key:
            return True
        if self.llm_provider == "openai" and self.openai_api_key:
            return True
        return False


@lru_cache()
def get_settings() -> Settings:
    return Settings()
