"""app/services/vector_service.py — ChromaDB vector store abstraction."""
from __future__ import annotations
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class VectorService:
    def __init__(self, persist_dir: str, collection_name: str):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def _init(self):
        if self._client is None:
            logger.info(f"Initializing ChromaDB at {self.persist_dir}")
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB collection '{self.collection_name}' ready. "
                        f"Count: {self._collection.count()}")

    @property
    def collection(self):
        self._init()
        return self._collection

    def upsert(self, ids: List[str], documents: List[str], embeddings: List[List[float]],
               metadatas: Optional[List[Dict]] = None):
        self._init()
        if metadatas is None:
            metadatas = [{}] * len(ids)
        # ChromaDB upsert in batches to avoid memory issues
        batch = 100
        for i in range(0, len(ids), batch):
            self.collection.upsert(
                ids=ids[i:i+batch],
                documents=documents[i:i+batch],
                embeddings=embeddings[i:i+batch],
                metadatas=metadatas[i:i+batch],
            )
        logger.info(f"Upserted {len(ids)} documents to ChromaDB.")

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        self._init()
        count = self.collection.count()
        if count == 0:
            return []
        n = min(n_results, count)
        kwargs = {"query_embeddings": [query_embedding], "n_results": n, "include": ["documents", "metadatas", "distances"]}
        if where:
            kwargs["where"] = where
        results = self.collection.query(**kwargs)
        output = []
        for i, doc_id in enumerate(results["ids"][0]):
            output.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 1.0,
                "similarity": 1.0 - results["distances"][0][i],
            })
        return output

    def count(self) -> int:
        self._init()
        return self.collection.count()

    def delete(self, ids: List[str]):
        self._init()
        self.collection.delete(ids=ids)

    def reset(self):
        if self._client:
            self._client.delete_collection(self.collection_name)
            self._collection = None
            self._init()


@lru_cache()
def get_vector_service() -> VectorService:
    settings = get_settings()
    return VectorService(settings.chroma_persist_dir, settings.chroma_collection)
