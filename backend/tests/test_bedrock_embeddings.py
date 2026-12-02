import json

from tests.conftest import FakeAWS, FakeBody


def test_titan_v2_body_and_dimension(settings_env, fake_aws):
    settings_env(embedding_provider="bedrock_titan", bedrock_titan_embedding_dim=256)
    fake = fake_aws(FakeAWS(invoke_model=lambda **kw: {"body": FakeBody({"embedding": [0.1] * 256})}))
    from app.services.embedding_service import get_embedding_service
    emb = get_embedding_service()
    vecs = emb.embed_documents(["a", "b", "c"])
    assert len(vecs) == 3 and len(vecs[0]) == 256
    body = json.loads(fake.calls[0][1]["body"])
    assert body["dimensions"] == 256 and body["normalize"] is True
    assert fake.calls[0][1]["modelId"] == "amazon.titan-embed-text-v2:0"


def test_cohere_uses_asymmetric_input_types(settings_env, fake_aws):
    settings_env(embedding_provider="bedrock_cohere")
    fake = fake_aws(FakeAWS(invoke_model=lambda **kw: {
        "body": FakeBody({"embeddings": [[0.0] * 1024 for _ in json.loads(kw["body"])["texts"]]})}))
    from app.services.embedding_service import get_embedding_service
    emb = get_embedding_service()
    emb.embed_documents(["doc"] * 100)          # > 96 → two batches
    emb.embed_query("క్రికెట్ కోచ్ సినిమా")
    types = [json.loads(kw["body"])["input_type"] for _, kw in fake.calls]
    sizes = [len(json.loads(kw["body"])["texts"]) for _, kw in fake.calls]
    assert types == ["search_document", "search_document", "search_query"]
    assert sizes == [96, 4, 1]


def test_each_embedding_model_gets_its_own_collection(settings_env):
    from app.config import get_settings
    settings_env(embedding_provider="local")
    local = get_settings().vector_collection_name
    settings_env(embedding_provider="bedrock_titan")
    titan = get_settings().vector_collection_name
    settings_env(embedding_provider="bedrock_cohere")
    cohere = get_settings().vector_collection_name
    assert len({local, titan, cohere}) == 3
    assert local == "movie_documents"
