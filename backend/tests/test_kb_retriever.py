import pytest

from tests.conftest import FakeAWS


def _result(mid=None, uri=None, score=0.9, text="doc"):
    r = {"content": {"text": text}, "score": score, "metadata": {}}
    if mid:
        r["metadata"]["movie_id"] = mid
    if uri:
        r["location"] = {"s3Location": {"uri": uri}}
    return r


def test_kb_retrieve_maps_movie_ids_and_filters(settings_env, fake_aws):
    settings_env(retriever="bedrock_kb", bedrock_kb_id="KB123")
    fake = fake_aws(FakeAWS(retrieve={"retrievalResults": [
        _result(mid="jersey-2019", score=0.91),
        _result(mid="jersey-2019", score=0.80),                                  # 2nd chunk, same movie
        _result(uri="s3://bucket/cineraga/documents/evaru-2019.txt", score=0.7),  # id from file name
    ]}))
    from app.services.kb_retriever import kb_retrieve
    out = kb_retrieve("cricket coach", n_results=5, languages=["te", "hi"])
    assert [r["id"] for r in out] == ["jersey-2019", "evaru-2019"]
    kw = fake.calls[0][1]
    assert kw["knowledgeBaseId"] == "KB123"
    vcfg = kw["retrievalConfiguration"]["vectorSearchConfiguration"]
    assert vcfg["overrideSearchType"] == "HYBRID"
    assert vcfg["filter"] == {"orAll": [{"equals": {"key": "language", "value": "te"}},
                                        {"equals": {"key": "language", "value": "hi"}}]}


def test_kb_falls_back_to_semantic_when_hybrid_unsupported(settings_env, fake_aws):
    settings_env(retriever="bedrock_kb", bedrock_kb_id="KB123")
    calls = {"n": 0}

    def retrieve(**kw):
        calls["n"] += 1
        if "overrideSearchType" in kw["retrievalConfiguration"]["vectorSearchConfiguration"]:
            raise FakeAWS.exceptions.ValidationException("HYBRID not supported")
        return {"retrievalResults": [_result(mid="hit-2020")]}

    fake_aws(FakeAWS(retrieve=retrieve))
    from app.services.kb_retriever import kb_retrieve
    assert [r["id"] for r in kb_retrieve("serial killer")] == ["hit-2020"]
    assert calls["n"] == 2


def test_kb_requires_id(settings_env):
    settings_env(retriever="bedrock_kb", bedrock_kb_id="")
    from app.services.kb_retriever import kb_retrieve
    with pytest.raises(ValueError):
        kb_retrieve("x")
