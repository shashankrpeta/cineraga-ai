"""app/services/vector_service.py — Vector store abstraction.

VECTOR_DB_PROVIDER:
  chroma    embedded ChromaDB on local disk (default, zero setup)
  pgvector  PostgreSQL + pgvector extension: vectors live next to the relational data,
            no extra service to run. Uses HNSW indexes with cosine distance.

Both backends expose the same interface, and both store one collection/table per
embedding model (Settings.vector_collection_name).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    provider = "base"

    def upsert(self, ids: List[str], documents: List[str], embeddings: List[List[float]],
               metadatas: Optional[List[Dict]] = None) -> None:
        raise NotImplementedError

    def search(self, query_embedding: List[float], n_results: int = 10,
               where: Optional[Dict] = None) -> List[Dict]:
        """Return [{id, document, metadata, distance, similarity}] sorted by similarity desc."""
        raise NotImplementedError

    def get_embeddings(self, ids: List[str]) -> Dict[str, List[float]]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def delete(self, ids: List[str]) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


# ── ChromaDB ──────────────────────────────────────────────────────────────────

class ChromaVectorStore(VectorStore):
    provider = "chroma"

    def __init__(self, persist_dir: str, collection_name: str):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    def _init(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            logger.info(f"Initializing ChromaDB at {self.persist_dir}")
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        if self._collection is None:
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

    def upsert(self, ids, documents, embeddings, metadatas=None):
        if metadatas is None:
            metadatas = [{}] * len(ids)
        batch = 100
        for i in range(0, len(ids), batch):
            self.collection.upsert(
                ids=ids[i:i + batch],
                documents=documents[i:i + batch],
                embeddings=embeddings[i:i + batch],
                metadatas=metadatas[i:i + batch],
            )
        logger.info(f"Upserted {len(ids)} documents to ChromaDB '{self.collection_name}'.")

    def search(self, query_embedding, n_results=10, where=None):
        count = self.collection.count()
        if count == 0:
            return []
        kwargs = {"query_embeddings": [list(query_embedding)], "n_results": min(n_results, count),
                  "include": ["documents", "metadatas", "distances"]}
        if where:
            kwargs["where"] = where
        results = self.collection.query(**kwargs)
        metadatas = results.get("metadatas")
        output = []
        for i, doc_id in enumerate(results["ids"][0]):
            dist = results["distances"][0][i]
            output.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": metadatas[0][i] if metadatas is not None else {},
                "distance": dist,
                "similarity": 1.0 - dist,
            })
        return output

    def get_embeddings(self, ids):
        if not ids:
            return {}
        got = self.collection.get(ids=list(ids), include=["embeddings"])
        embs = got.get("embeddings")
        if embs is None:  # newer Chroma returns numpy arrays: never use `or` / truthiness here
            return {}
        return {mid: list(map(float, e)) for mid, e in zip(got["ids"], embs) if e is not None}

    def count(self):
        return self.collection.count()

    def delete(self, ids):
        self.collection.delete(ids=ids)

    def reset(self):
        self._init()
        self._client.delete_collection(self.collection_name)
        self._collection = None
        self._init()


# ── PostgreSQL + pgvector ─────────────────────────────────────────────────────

def _vector_literal(vec: List[float]) -> str:
    return "[" + ",".join(f"{float(x):.7f}" for x in vec) + "]"


class PgVectorStore(VectorStore):
    """Stores (id, document, metadata JSONB, embedding vector(d)) in one table per collection."""
    provider = "pgvector"

    def __init__(self, url: str, collection_name: str):
        from sqlalchemy import create_engine
        self.table = re.sub(r"[^a-z0-9_]", "_", collection_name.lower())
        self.engine = create_engine(url, pool_pre_ping=True)
        self._ready = False

    def _table_exists(self, conn) -> bool:
        from sqlalchemy import text
        return bool(conn.execute(text("SELECT to_regclass(:t)"), {"t": self.table}).scalar())

    def _ensure_table(self, dim: int) -> None:
        if self._ready:
            return
        from sqlalchemy import text
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(
                f"CREATE TABLE IF NOT EXISTS {self.table} ("
                f" id TEXT PRIMARY KEY, document TEXT NOT NULL,"
                f" metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,"
                f" embedding vector({int(dim)}) NOT NULL)"
            ))
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
                f"USING hnsw (embedding vector_cosine_ops)"
            ))
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS {self.table}_lang ON {self.table} ((metadata->>'language'))"
            ))
        self._ready = True

    @staticmethod
    def _where_sql(where: Optional[Dict], params: Dict[str, Any]) -> str:
        """Translate the Chroma-style filter subset we use: {field: value}, {"$or": [...]}, {"$and": [...]}."""
        if not where:
            return "TRUE"
        parts = []
        for key, val in where.items():
            if key in ("$or", "$and"):
                joiner = " OR " if key == "$or" else " AND "
                parts.append("(" + joiner.join(PgVectorStore._where_sql(w, params) for w in val) + ")")
            else:
                if not re.fullmatch(r"[A-Za-z0-9_]+", key):
                    raise ValueError(f"invalid metadata key {key!r}")
                p = f"p{len(params)}"
                params[p] = str(val)
                parts.append(f"metadata->>'{key}' = :{p}")
        return " AND ".join(parts)

    def upsert(self, ids, documents, embeddings, metadatas=None):
        if not ids:
            return
        from sqlalchemy import text
        self._ensure_table(len(embeddings[0]))
        metadatas = metadatas or [{}] * len(ids)
        rows = [
            {"id": i, "doc": d, "meta": json.dumps(m), "emb": _vector_literal(e)}
            for i, d, e, m in zip(ids, documents, embeddings, metadatas)
        ]
        with self.engine.begin() as conn:
            conn.execute(text(
                f"INSERT INTO {self.table} (id, document, metadata, embedding) "
                f"VALUES (:id, :doc, CAST(:meta AS jsonb), CAST(:emb AS vector)) "
                f"ON CONFLICT (id) DO UPDATE SET document = EXCLUDED.document, "
                f"metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"
            ), rows)
        logger.info(f"Upserted {len(ids)} documents to pgvector table '{self.table}'.")

    def search(self, query_embedding, n_results=10, where=None):
        from sqlalchemy import text
        with self.engine.connect() as conn:
            if not self._table_exists(conn):
                return []
            params: Dict[str, Any] = {"q": _vector_literal(query_embedding), "n": int(n_results)}
            where_sql = self._where_sql(where, params)
            rows = conn.execute(text(
                f"SELECT id, document, metadata, embedding <=> CAST(:q AS vector) AS distance "
                f"FROM {self.table} WHERE {where_sql} ORDER BY distance LIMIT :n"
            ), params).fetchall()
        return [{
            "id": r.id, "document": r.document, "metadata": r.metadata or {},
            "distance": float(r.distance), "similarity": 1.0 - float(r.distance),
        } for r in rows]

    def get_embeddings(self, ids):
        if not ids:
            return {}
        from sqlalchemy import text, bindparam
        with self.engine.connect() as conn:
            if not self._table_exists(conn):
                return {}
            stmt = text(f"SELECT id, embedding::text AS e FROM {self.table} WHERE id IN :ids") \
                .bindparams(bindparam("ids", expanding=True))
            rows = conn.execute(stmt, {"ids": list(ids)}).fetchall()
        return {r.id: json.loads(r.e) for r in rows}

    def count(self):
        from sqlalchemy import text
        with self.engine.connect() as conn:
            if not self._table_exists(conn):
                return 0
            return int(conn.execute(text(f"SELECT count(*) FROM {self.table}")).scalar())

    def delete(self, ids):
        from sqlalchemy import text, bindparam
        stmt = text(f"DELETE FROM {self.table} WHERE id IN :ids").bindparams(bindparam("ids", expanding=True))
        with self.engine.begin() as conn:
            conn.execute(stmt, {"ids": list(ids)})

    def reset(self):
        from sqlalchemy import text
        with self.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {self.table}"))
        self._ready = False


# Backwards-compatible name
VectorService = ChromaVectorStore


@lru_cache()
def get_vector_service() -> VectorStore:
    s = get_settings()
    if s.vector_db_provider == "pgvector":
        url = s.pgvector_url or s.database_url
        if not url.startswith("postgresql"):
            raise ValueError("VECTOR_DB_PROVIDER=pgvector needs a PostgreSQL PGVECTOR_URL or DATABASE_URL")
        return PgVectorStore(url, s.vector_collection_name)
    if s.vector_db_provider != "chroma":
        logger.warning(f"VECTOR_DB_PROVIDER={s.vector_db_provider!r} is not implemented; using chroma.")
    return ChromaVectorStore(s.chroma_persist_dir, s.vector_collection_name)
