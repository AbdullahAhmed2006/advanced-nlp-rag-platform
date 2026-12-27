from nlp_rag.evaluation import (faithfulness, ndcg_at_k, recall_at_k,
                                reciprocal_rank)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0
    assert recall_at_k([], {"a"}, k=5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_perfect_and_imperfect():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0
    assert 0 < ndcg_at_k(["x", "a"], {"a"}, k=2) < 1.0


def test_faithfulness_grounded_vs_invented():
    sources = ["Transformers use self-attention with queries and keys."]
    grounded = faithfulness("Transformers use self-attention", sources)
    invented = faithfulness("Quantum bananas orbit Jupiter silently", sources)
    assert grounded == 1.0
    assert invented == 0.0
