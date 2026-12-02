import pytest

from app.services.vector_service import ChromaVectorStore, PgVectorStore, _vector_literal


def test_pgvector_where_translation():
    params = {}
    sql = PgVectorStore._where_sql({"$or": [{"language": "te"}, {"language": "hi"}]}, params)
    assert sql == "(metadata->>'language' = :p0 OR metadata->>'language' = :p1)"
    assert params == {"p0": "te", "p1": "hi"}
    assert PgVectorStore._where_sql(None, {}) == "TRUE"


def test_pgvector_rejects_injection_in_keys():
    with pytest.raises(ValueError):
        PgVectorStore._where_sql({"language'; DROP TABLE x; --": "te"}, {})


def test_vector_literal():
    assert _vector_literal([1, 0.5]) == "[1.0000000,0.5000000]"


def test_chroma_roundtrip_and_reset(tmp_path):
    store = ChromaVectorStore(str(tmp_path), "unit_test")
    store.upsert(["a", "b"], ["doc a", "doc b"], [[1.0, 0.0], [0.0, 1.0]],
                 [{"language": "te"}, {"language": "hi"}])
    hits = store.search([1.0, 0.0], n_results=2)
    assert hits[0]["id"] == "a" and hits[0]["similarity"] > 0.99
    assert [h["id"] for h in store.search([1.0, 0.0], 2, where={"language": "hi"})] == ["b"]
    assert set(store.get_embeddings(["a", "b"])) == {"a", "b"}
    store.reset()
    assert store.count() == 0  # reset used to leave the collection unusable
