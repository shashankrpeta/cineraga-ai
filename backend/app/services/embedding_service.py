"""app/services/embedding_service.py — Pluggable embedding providers.

EMBEDDING_PROVIDER:
  local           sentence-transformers (all-MiniLM-L6-v2, 384-d, English only, free, offline)
  bedrock_titan   Amazon Titan Text Embeddings V2 on Bedrock (256/512/1024-d, normalized)
  bedrock_cohere  Cohere Embed Multilingual v3 on Bedrock (1024-d, 100+ languages incl. Telugu)

Each provider writes to its own vector collection (see Settings.vector_collection_name),
because vectors from different models are not comparable and dimensions differ.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import List

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Base interface. `embed_documents` for indexing, `embed_query` for search —
    asymmetric models (Cohere) embed the two differently."""

    provider = "base"
    model_name = ""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    # Backwards-compatible aliases used by older scripts
    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.embed_documents(texts)

    def embed_one(self, text: str) -> List[float]:
        return self.embed_query(text)

    def _load_model(self):  # preload hook used at app startup
        pass


class LocalEmbeddingService(EmbeddingService):
    provider = "local"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._load_model()
        vecs = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vecs.tolist()

    @property
    def dimension(self) -> int:
        self._load_model()
        return self._model.get_sentence_embedding_dimension()


class BedrockTitanEmbeddingService(EmbeddingService):
    """Titan V2 takes one text per InvokeModel call, so batches run concurrently."""
    provider = "bedrock_titan"

    def __init__(self, model_id: str, dimension: int = 1024):
        self.model_name = model_id
        self.dimension = dimension

    def _embed_single(self, text: str) -> List[float]:
        from app.services.aws import get_client
        body = json.dumps({"inputText": text[:40000], "dimensions": self.dimension, "normalize": True})
        resp = get_client("bedrock-runtime").invoke_model(
            modelId=self.model_name, body=body,
            contentType="application/json", accept="application/json",
        )
        return json.loads(resp["body"].read())["embedding"]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(self._embed_single, texts))


class BedrockCohereEmbeddingService(EmbeddingService):
    """Cohere Embed v3 accepts up to 96 texts per call and needs an input_type."""
    provider = "bedrock_cohere"
    batch_size = 96
    dimension = 1024

    def __init__(self, model_id: str):
        self.model_name = model_id

    def _invoke(self, texts: List[str], input_type: str) -> List[List[float]]:
        from app.services.aws import get_client
        body = json.dumps({"texts": [t[:2048] for t in texts], "input_type": input_type, "truncate": "END"})
        resp = get_client("bedrock-runtime").invoke_model(
            modelId=self.model_name, body=body,
            contentType="application/json", accept="application/json",
        )
        return json.loads(resp["body"].read())["embeddings"]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._invoke(texts[i:i + self.batch_size], "search_document"))
        return out

    def embed_query(self, text: str) -> List[float]:
        return self._invoke([text], "search_query")[0]


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    s = get_settings()
    if s.embedding_provider == "bedrock_titan":
        return BedrockTitanEmbeddingService(s.bedrock_titan_embedding_model_id, s.bedrock_titan_embedding_dim)
    if s.embedding_provider == "bedrock_cohere":
        return BedrockCohereEmbeddingService(s.bedrock_cohere_embedding_model_id)
    if s.embedding_provider != "local":
        logger.warning(f"Unknown EMBEDDING_PROVIDER={s.embedding_provider!r}; using local.")
    return LocalEmbeddingService(s.embedding_model)
