from app.services.keyword_search import BM25Index, fuse_scores, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("Suggest a movie with Sathyaraj as the coach") == ["sathyaraj", "coach"]


def test_bm25_prefers_rare_exact_terms():
    idx = BM25Index({
        "jersey": "cricket drama Sathyaraj plays coach Murthy mentor",
        "maharshi": "drama about a village and a businessman",
        "pushpa": "action drama smuggling",
    })
    hits = idx.search("coach Murthy")
    assert hits[0][0] == "jersey"
    assert idx.search("drama", allowed={"pushpa"})[0][0] == "pushpa"
    assert idx.search("zzz") == []


def test_fuse_scores_convex_and_normalized():
    fused = fuse_scores({"a": 0.8, "b": 0.6}, {"b": 10.0, "c": 2.0}, alpha=0.5)
    assert fused["b"] > fused["a"]            # strong keyword match wins
    assert fused["c"] == 0.0                  # min BM25 normalizes to 0, no vector score
    assert all(0.0 <= v <= 1.0 for v in fused.values())
