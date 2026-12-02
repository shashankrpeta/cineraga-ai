"""app/services/retrieval.py — First-stage document retrieval, independent of the agent.

    query ─┬─ RETRIEVER=local ── embed query ─ vector store (Chroma | pgvector) ─┐
           │                                   + BM25 keyword search (hybrid) ──┤─ fuse ─ rerank ─ top-n
           └─ RETRIEVER=bedrock_kb ── Bedrock Knowledge Base Retrieve API ──────┘

Returns [{movie_id, score, vector_score, keyword_score, rerank_score, document}].
The agent's semantic-search node and the eval harness both call `retrieve()`, so
offline scores measure exactly what users get.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _chroma_where(languages: Optional[List[str]]) -> Optional[Dict]:
    if not languages:
        return None
    if len(languages) == 1:
        return {"language": languages[0]}
    return {"$or": [{"language": lang} for lang in languages]}


def retrieve(query: str, n_results: int = 50, languages: Optional[List[str]] = None,
             query_embedding: Optional[List[float]] = None) -> List[Dict]:
    s = get_settings()
    hybrid = s.search_mode == "hybrid"

    # ── 1. Dense retrieval ───────────────────────────────────────────────────
    if s.retriever == "bedrock_kb":
        from app.services.kb_retriever import kb_retrieve
        dense = kb_retrieve(query, n_results=n_results, languages=languages, hybrid=hybrid)
        docs = {d["id"]: d["document"] for d in dense}
        vector_scores = {d["id"]: d["similarity"] for d in dense}
        keyword_scores: Dict[str, float] = {}
        hybrid = False  # the KB fuses keyword + vector itself (when its vector store supports it)
    else:
        from app.services.embedding_service import get_embedding_service
        from app.services.vector_service import get_vector_service
        qvec = query_embedding if query_embedding is not None else get_embedding_service().embed_query(query)
        dense = get_vector_service().search(qvec, n_results=n_results, where=_chroma_where(languages))
        docs = {d["id"]: d["document"] for d in dense}
        vector_scores = {d["id"]: max(0.0, d["similarity"]) for d in dense}
        keyword_scores = {}

    # ── 2. Sparse (BM25) retrieval + fusion ──────────────────────────────────
    if hybrid:
        from app.services.keyword_search import keyword_search, fuse_scores
        allowed = None
        if languages:
            allowed = _movie_ids_in_languages(languages)
        keyword_scores = dict(keyword_search(query, n=n_results, allowed=allowed))
        missing = [mid for mid in keyword_scores if mid not in docs]
        if missing:
            docs.update(_documents_for(missing))
            # Give keyword-only hits their real cosine similarity instead of 0
            try:
                from app.services.embedding_service import get_embedding_service
                from app.services.vector_service import get_vector_service
                import numpy as np
                qv = np.asarray(query_embedding if query_embedding is not None
                                else get_embedding_service().embed_query(query))
                for mid, emb in get_vector_service().get_embeddings(missing).items():
                    vector_scores[mid] = max(0.0, float(np.dot(qv, np.asarray(emb))))
            except Exception as e:
                logger.debug(f"[Retrieval] could not score keyword-only hits: {e}")
        scores = fuse_scores(vector_scores, keyword_scores, s.hybrid_alpha)
    else:
        scores = dict(vector_scores)

    ranked = sorted(scores, key=scores.get, reverse=True)[:n_results]
    results = [{
        "movie_id": mid,
        "score": scores[mid],
        "vector_score": vector_scores.get(mid, 0.0),
        "keyword_score": keyword_scores.get(mid, 0.0),
        "rerank_score": None,
        "document": docs.get(mid, ""),
    } for mid in ranked]

    # ── 3. Rerank the head of the list ───────────────────────────────────────
    from app.services.reranker import get_reranker
    reranker = get_reranker()
    if reranker and results:
        head = results[: s.rerank_top_n]
        try:
            rr = reranker.score(query, [r["document"] for r in head])
            for r, sc in zip(head, rr):
                r["rerank_score"] = sc
                # Blend rather than replace, so one noisy rerank score can't erase a strong match
                r["score"] = 0.3 * r["score"] + 0.7 * sc
            head.sort(key=lambda r: r["score"], reverse=True)
            results = head + results[s.rerank_top_n:]
        except Exception as e:
            logger.warning(f"[Retrieval] reranker failed (non-fatal): {e}")

    return results


def _movie_ids_in_languages(languages: List[str]) -> set:
    from app.db.database import SessionLocal
    from app.db.models import Movie
    db = SessionLocal()
    try:
        return {r.id for r in db.query(Movie.id).filter(Movie.language.in_(languages)).all()}
    finally:
        db.close()


def _documents_for(movie_ids: List[str]) -> Dict[str, str]:
    from app.db.database import SessionLocal
    from app.db.models import MovieSearchDocument
    db = SessionLocal()
    try:
        rows = db.query(MovieSearchDocument.movie_id, MovieSearchDocument.document_text) \
            .filter(MovieSearchDocument.movie_id.in_(movie_ids)).all()
        return {r.movie_id: r.document_text for r in rows}
    finally:
        db.close()
