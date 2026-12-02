"""eval/metrics.py — Ranking metrics for retrieval evaluation.

`relevant` maps movie_id → graded relevance: 2 = the answer / a primary match,
1 = an acceptable match. Anything absent is 0.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence


def hit_at_k(ranked: Sequence[str], relevant: Dict[str, int], k: int, min_grade: int = 2) -> float:
    """1.0 if any item with grade ≥ min_grade is in the top k. Hit@1 with min_grade=2 is
    'did we put *the* answer first' — the main metric for partial-memory lookups."""
    top = ranked[:k]
    if not any(g >= min_grade for g in relevant.values()):
        min_grade = 1
    return 1.0 if any(relevant.get(m, 0) >= min_grade for m in top) else 0.0


def recall_at_k(ranked: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    rel = {m for m, g in relevant.items() if g > 0}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def precision_at_k(ranked: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for m in ranked[:k] if relevant.get(m, 0) > 0) / k


def reciprocal_rank(ranked: Sequence[str], relevant: Dict[str, int]) -> float:
    for i, m in enumerate(ranked, 1):
        if relevant.get(m, 0) > 0:
            return 1.0 / i
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    gains = [relevant.get(m, 0) for m in ranked]
    ideal = sorted(relevant.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0


def score_query(ranked: List[str], relevant: Dict[str, int]) -> Dict[str, float]:
    return {
        "hit@1": hit_at_k(ranked, relevant, 1),
        "hit@3": hit_at_k(ranked, relevant, 3),
        "recall@3": recall_at_k(ranked, relevant, 3),
        "recall@5": recall_at_k(ranked, relevant, 5),
        "mrr": reciprocal_rank(ranked, relevant),
        "ndcg@5": ndcg_at_k(ranked, relevant, 5),
    }


def mean_scores(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
