from rag.metrics import recall_at_k, reciprocal_rank
from rag.retrieval import rrf, tokenize


def test_tokenize_splits_camel_case():
    toks = tokenize("Array.prototype.forEach")
    assert "foreach" in toks and "for" in toks and "each" in toks and "array" in toks


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["c", "b", "d"]])
    ids = [i for i, _ in fused]
    assert ids[0] in {"b", "c"}  # present in both lists
    assert ids.index("d") > ids.index("b")


def test_metrics():
    sources = ["reference/x/index.md", "reference/global_objects/array/map/index.md"]
    assert recall_at_k(sources, ["array/map"], 1) == 0.0
    assert recall_at_k(sources, ["array/map"], 2) == 1.0
    assert reciprocal_rank(sources, ["array/map"]) == 0.5
    assert reciprocal_rank(sources, ["nothing"]) == 0.0
