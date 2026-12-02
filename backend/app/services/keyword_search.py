"""app/services/keyword_search.py — BM25 keyword search over the movie search documents.

Used with vector search for hybrid retrieval. Vector search finds paraphrases
("edge of the seat" ≈ "gripping thriller"); BM25 finds exact rare tokens that small
embedding models blur: character names, actor names, titles ("Murthy", "Tillu", "RAW").

The index is built in memory from the movie_search_documents table and rebuilt when
the document count changes. That is fine up to tens of thousands of movies; beyond
that, use PostgreSQL full-text search or OpenSearch.
"""
from __future__ import annotations

import math
import re
import threading
from collections import Counter
from typing import Dict, List, Optional, Tuple

_TOKEN = re.compile(r"[\w']+", re.UNICODE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "is", "are", "was",
    "be", "by", "at", "as", "it", "its", "this", "that", "from", "movie", "movies", "film",
    "films", "me", "i", "some", "want", "watch", "show", "find", "suggest", "recommend",
    "where", "who", "which", "what", "his", "her", "he", "she", "they", "their", "s",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP and len(t) > 1]


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.75)."""

    def __init__(self, docs: Dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = list(docs.keys())
        self.tfs = [Counter(tokenize(docs[i])) for i in self.ids]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, n: int = 50, allowed: Optional[set] = None) -> List[Tuple[str, float]]:
        q = tokenize(query)
        if not q or not self.ids:
            return []
        scores = []
        for idx, tf in enumerate(self.tfs):
            mid = self.ids[idx]
            if allowed is not None and mid not in allowed:
                continue
            s = 0.0
            dl = self.lens[idx]
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if s > 0:
                scores.append((mid, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]


_lock = threading.Lock()
_index: Optional[BM25Index] = None
_index_size = -1


def invalidate() -> None:
    global _index, _index_size
    with _lock:
        _index, _index_size = None, -1


def get_index() -> BM25Index:
    """Build (or reuse) the index over movie_id → document_text."""
    global _index, _index_size
    from app.db.database import SessionLocal
    from app.db.models import MovieSearchDocument
    from sqlalchemy import func

    db = SessionLocal()
    try:
        size = db.query(func.count(MovieSearchDocument.id)).scalar() or 0
        with _lock:
            if _index is not None and size == _index_size:
                return _index
            rows = db.query(MovieSearchDocument.movie_id, MovieSearchDocument.document_text).all()
            _index = BM25Index({r.movie_id: r.document_text for r in rows})
            _index_size = size
            return _index
    finally:
        db.close()


def keyword_search(query: str, n: int = 50, allowed: Optional[set] = None) -> List[Tuple[str, float]]:
    return get_index().search(query, n=n, allowed=allowed)


def fuse_scores(vector: Dict[str, float], keyword: Dict[str, float], alpha: float) -> Dict[str, float]:
    """Convex combination of min-max-normalized scores: alpha·vector + (1-alpha)·bm25.

    Kept on the 0–1 scale the ranker expects (unlike reciprocal rank fusion, whose scores
    are ~0.01–0.03 and would need rescaling for the weighted ranker).
    """
    def norm(d: Dict[str, float]) -> Dict[str, float]:
        if not d:
            return {}
        lo, hi = min(d.values()), max(d.values())
        if hi - lo < 1e-9:
            return {k: 1.0 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}

    # Vector similarities are already cosine on 0–1; only BM25 needs rescaling.
    kw = norm(keyword)
    ids = set(vector) | set(kw)
    return {i: alpha * vector.get(i, 0.0) + (1 - alpha) * kw.get(i, 0.0) for i in ids}
