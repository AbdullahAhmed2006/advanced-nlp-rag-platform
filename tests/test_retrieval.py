from nlp_rag.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion
from nlp_rag.text import Document, chunk_document


def _chunks():
    docs = [
        Document("attention", "Self-attention lets transformers weigh token "
                              "relationships using queries keys and values."),
        Document("lstm", "LSTM networks use forget input and output gates to "
                         "remember long sequences without vanishing gradients."),
        Document("cooking", "To cook rice, rinse it, add water, and simmer "
                            "for eighteen minutes on low heat."),
        Document("roman", "University mein attendance 75 percent honi chahiye "
                          "warna final exam nahi de saktay."),
    ]
    return [c for d in docs for c in chunk_document(d)]


def test_bm25_ranks_exact_terms_first():
    chunks = _chunks()
    index = BM25Index(chunks)
    scores = index.scores("forget gate LSTM")
    assert chunks[int(scores.argmax())].doc_id == "lstm"


def test_rrf_fusion_math():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 3]], k=60)
    # Doc 0: ranks 1 and 2 -> 1/61 + 1/62. Doc 1: ranks 2 and 1 -> same.
    assert abs(fused[0] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(fused[0] - fused[1]) < 1e-12
    assert fused[2] < fused[0]


def test_hybrid_search_finds_relevant_chunk():
    retriever = HybridRetriever(_chunks(), use_sentence_transformers=False)
    results = retriever.search("how do transformers use attention queries and keys?")
    assert results
    assert results[0].chunk.doc_id == "attention"
    assert results[0].bm25_rank is not None
    assert results[0].dense_rank is not None


def test_hybrid_search_roman_urdu():
    retriever = HybridRetriever(_chunks(), use_sentence_transformers=False)
    results = retriever.search("attendance kitni honi chahiye university mein?")
    assert results and results[0].chunk.doc_id == "roman"


def test_search_empty_query_and_no_match():
    retriever = HybridRetriever(_chunks(), use_sentence_transformers=False)
    assert retriever.search("") == []
    assert retriever.search("zzzqqq nonexistentterm") == []
