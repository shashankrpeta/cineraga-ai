import math

from eval.metrics import hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank, score_query


REL = {"a": 2, "b": 1}


def test_hit_at_k_requires_primary_answer():
    assert hit_at_k(["b", "a"], REL, 1) == 0.0  # 'b' is only acceptable
    assert hit_at_k(["b", "a"], REL, 2) == 1.0


def test_hit_at_k_falls_back_to_grade_1_when_no_primary():
    assert hit_at_k(["x", "b"], {"b": 1}, 2) == 1.0


def test_recall_and_mrr():
    assert recall_at_k(["a", "x", "b"], REL, 2) == 0.5
    assert reciprocal_rank(["x", "y", "b"], REL) == 1 / 3
    assert reciprocal_rank(["x"], REL) == 0.0


def test_ndcg_perfect_and_swapped():
    assert ndcg_at_k(["a", "b"], REL, 5) == 1.0
    swapped = ndcg_at_k(["b", "a"], REL, 5)
    expected = ((2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)) / (3 + 1 / math.log2(3))
    assert math.isclose(swapped, expected)


def test_score_query_keys():
    assert set(score_query(["a"], REL)) == {"hit@1", "hit@3", "recall@3", "recall@5", "mrr", "ndcg@5"}
