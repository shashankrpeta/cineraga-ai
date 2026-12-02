#!/usr/bin/env python3
"""scripts/generate_embeddings.py — Embed search documents and index them in the vector store.

Uses EMBEDDING_PROVIDER (local | bedrock_titan | bedrock_cohere) and VECTOR_DB_PROVIDER
(chroma | pgvector). Each embedding model gets its own collection/table.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db.database import init_db, SessionLocal
from app.db import crud
from app.db.models import Movie
from app.services.embedding_service import get_embedding_service
from app.services.vector_service import get_vector_service
from app.utils.logging import get_logger

logger = get_logger("generate_embeddings")


def main():
    init_db()
    db = SessionLocal()
    emb = get_embedding_service()
    vec = get_vector_service()

    try:
        docs = crud.get_all_documents(db)
        if not docs:
            logger.error("No search documents found. Run build_search_documents.py first.")
            return

        logger.info(f"Generating embeddings for {len(docs)} documents...")

        # Fetch movie metadata for ChromaDB metadata field
        movie_map = {m.id: m for m in db.query(Movie).all()}

        ids, texts, metadatas = [], [], []
        for doc in docs:
            movie = movie_map.get(doc.movie_id)
            if not movie:
                continue
            ids.append(doc.movie_id)   # use movie_id as the Chroma ID
            texts.append(doc.document_text)
            metadatas.append({
                "title": movie.title or "",
                "language": movie.language or "",
                "year": str(movie.year or ""),
                "genres": ",".join(movie.genres or []),
            })

        logger.info("Embedding texts (this may take a minute)...")
        embeddings = emb.embed_documents(texts)

        logger.info(f"Indexing to {vec.provider} ({emb.provider}: {emb.model_name})...")
        vec.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

        # Mark all as embedded
        for doc in docs:
            crud.mark_document_embedded(db, doc.id)

        logger.info(f"Done. Vector store now has {vec.count()} documents.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
