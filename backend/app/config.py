"""app/config.py — All settings loaded from environment variables."""
from __future__ import annotations

import re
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
    vector_db_provider: str = "chroma"  # "chroma" | "pgvector"
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "movie_documents"
    # pgvector: defaults to DATABASE_URL when it is a PostgreSQL URL
    pgvector_url: Optional[str] = None

    # Embeddings
    embedding_provider: str = "local"  # "local" | "bedrock_titan" | "bedrock_cohere"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    bedrock_titan_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_titan_embedding_dim: int = 1024  # 256 | 512 | 1024
    bedrock_cohere_embedding_model_id: str = "cohere.embed-multilingual-v3"

    # Retrieval
    retriever: str = "local"           # "local" (own vector store) | "bedrock_kb"
    search_mode: str = "hybrid"        # "vector" | "hybrid" (BM25 + vector)
    hybrid_alpha: float = 0.65         # weight of vector score in hybrid fusion
    reranker: str = "none"             # "none" | "cross_encoder" | "bedrock"
    rerank_top_n: int = 30
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bedrock_rerank_model_id: str = "amazon.rerank-v1:0"

    # Bedrock Knowledge Base
    bedrock_kb_id: Optional[str] = None
    bedrock_kb_data_source_id: Optional[str] = None
    kb_s3_bucket: Optional[str] = None
    kb_s3_prefix: str = "cineraga/documents/"

    # LLM
    llm_provider: str = "none"  # "anthropic" | "openai" | "bedrock" | "none"
    use_llm: bool = False
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-haiku-5-5"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    # Any Converse-compatible model or inference profile ID works here
    # (Claude, Amazon Nova, Llama, Mistral ...). Check the IDs enabled in your region.
    bedrock_llm_model_id: str = "anthropic.claude-haiku-5-5"
    bedrock_judge_model_id: Optional[str] = None  # LLM-as-judge for eval; defaults to bedrock_llm_model_id

    # AWS
    aws_region: str = "us-east-1"
    aws_profile: Optional[str] = None

    # Guardrails
    guardrail_provider: str = "local"  # "none" | "local" | "bedrock"
    bedrock_guardrail_id: Optional[str] = None
    bedrock_guardrail_version: str = "DRAFT"
    grounding_threshold: float = 0.75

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
        if self.llm_provider == "bedrock":
            return True  # uses the standard AWS credential chain
        return False

    @property
    def vector_collection_name(self) -> str:
        """One collection per embedding model — vector dimensions differ between models."""
        if self.embedding_provider == "local":
            return self.chroma_collection  # keep the original name for backwards compatibility
        model = {
            "bedrock_titan": f"{self.bedrock_titan_embedding_model_id}-{self.bedrock_titan_embedding_dim}",
            "bedrock_cohere": self.bedrock_cohere_embedding_model_id,
        }.get(self.embedding_provider, self.embedding_provider)
        slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        return f"{self.chroma_collection}__{slug}"[:63]


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def reset_caches() -> None:
    """Clear every cached settings/service singleton — used by the eval harness and tests
    to switch configurations (embedding model, retriever, search mode) inside one process."""
    get_settings.cache_clear()
    from app.services import embedding_service, llm_service, vector_service, aws, reranker, guardrails
    from app.services import keyword_search
    for fn in (
        embedding_service.get_embedding_service,
        llm_service.get_llm_service,
        vector_service.get_vector_service,
        aws.get_client,
        reranker.get_reranker,
        guardrails.get_guardrail,
    ):
        fn.cache_clear()
    keyword_search.invalidate()
