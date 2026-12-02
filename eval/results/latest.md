_Generated 2026-12-02 17:50 UTC on 67 labeled queries (retrieval.jsonl). Re-run: `make eval`._

**First-stage retrieval**

| config | hit@1 | hit@3 | recall@5 | mrr | ndcg@5 | p50 ms |
|---|---|---|---|---|---|---|
| `vector` | 0.642 | 0.836 | 0.799 | 0.787 | 0.745 | 10 |
| `hybrid` | 0.776 | 0.881 | 0.851 | 0.870 | 0.837 | 10 |
| `hybrid_rerank` | 0.806 | 0.881 | 0.862 | 0.885 | 0.854 | 89 |

Hit@1 by query category (first-stage retrieval):

| config | actor | constraints | genre_mood | partial_memory | similar | telugu |
|---|---|---|---|---|---|---|
| `vector` | 1.00 | 0.20 | 0.69 | 0.81 | 0.00 | 0.29 |
| `hybrid` | 1.00 | 0.00 | 0.94 | 1.00 | 0.00 | 0.29 |
| `hybrid_rerank` | 1.00 | 0.20 | 1.00 | 1.00 | 0.00 | 0.29 |

**End-to-end agent (what users see)**

| config | hit@1 | hit@3 | recall@5 | mrr | ndcg@5 | grounded | p50 ms |
|---|---|---|---|---|---|---|---|
| `vector` | 0.612 | 0.791 | 0.800 | 0.763 | 0.740 | 100% | 23 |
| `hybrid` | 0.746 | 0.836 | 0.815 | 0.820 | 0.797 | 100% | 22 |
| `hybrid_rerank` | 0.791 | 0.881 | 0.815 | 0.843 | 0.818 | 100% | 100 |

Hit@1 by query category (end-to-end agent (what users see)):

| config | actor | constraints | genre_mood | partial_memory | similar | telugu |
|---|---|---|---|---|---|---|
| `vector` | 0.67 | 0.20 | 0.69 | 0.78 | 0.00 | 0.29 |
| `hybrid` | 1.00 | 0.40 | 0.88 | 0.91 | 0.00 | 0.29 |
| `hybrid_rerank` | 1.00 | 0.40 | 1.00 | 0.94 | 0.00 | 0.29 |

**Guardrails** (`local` provider, 20 cases)

| block recall | block precision | false-positive rate | PII masked |
|---|---|---|---|
| 100% | 100% | 0% | 100% |

