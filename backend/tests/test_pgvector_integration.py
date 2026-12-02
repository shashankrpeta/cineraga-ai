"""Integration test against a real PostgreSQL + pgvector. Runs in CI (service container);
skipped locally unless PGVECTOR_TEST_URL is set, e.g.
    docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
    PGVECTOR_TEST_URL=postgresql://postgres:postgres@localhost:5432/postgres pytest tests/test_pgvector_integration.py
"""
import os
import uuid

import pytest

URL = os.environ.get("PGVECTOR_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="PGVECTOR_TEST_URL not set")


def test_pgvector_roundtrip():
    from app.services.vector_service import PgVectorStore
    store = PgVectorStore(URL, f"it_{uuid.uuid4().hex[:8]}")
    try:
        assert store.count() == 0 and store.search([1.0, 0.0, 0.0]) == []
        store.upsert(
            ["a", "b", "c"], ["doc a", "doc b", "doc c"],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]],
            [{"language": "te"}, {"language": "hi"}, {"language": "te"}],
        )
        assert store.count() == 3
        hits = store.search([1.0, 0.0, 0.0], n_results=3)
        assert [h["id"] for h in hits][:2] == ["a", "c"]
        assert hits[0]["similarity"] > 0.99
        te = store.search([0.0, 1.0, 0.0], 3, where={"language": "te"})
        assert {h["id"] for h in te} == {"a", "c"}
        both = store.search([0.0, 1.0, 0.0], 3, where={"$or": [{"language": "te"}, {"language": "hi"}]})
        assert both[0]["id"] == "b"
        # upsert overwrites
        store.upsert(["a"], ["doc a v2"], [[0.0, 0.0, 1.0]], [{"language": "te"}])
        assert store.count() == 3
        assert store.search([0.0, 0.0, 1.0], 1)[0]["document"] == "doc a v2"
        assert set(store.get_embeddings(["a", "b"])) == {"a", "b"}
        store.delete(["b"])
        assert store.count() == 2
    finally:
        store.reset()
