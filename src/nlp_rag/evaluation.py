"""Evaluation: retrieval metrics (Recall@k, MRR, nDCG), RAG answer
heuristics (faithfulness, relevance), and a built-in benchmark runner.

An NLP system without measured quality is a demo, not engineering. Every
metric here is computed from real runs over the sample corpus — the numbers
in the README come from `scripts/run_benchmark.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .rag import RagEngine
from .retrieval import HybridRetriever
from .text import tokenize


def _dedupe(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    retrieved_ids = _dedupe(retrieved_ids)
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    retrieved_ids = _dedupe(retrieved_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    retrieved_ids = _dedupe(retrieved_ids)
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, doc_id in enumerate(retrieved_ids[:k], start=1)
              if doc_id in relevant_ids)
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def faithfulness(answer: str, source_texts: list[str]) -> float:
    """Fraction of answer content words that appear in the sources.
    A cheap, transparent proxy for 'did the answer invent things?' —
    1.0 means every word is grounded in retrieved text."""
    stop = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "hai",
             "mein", "ka", "ki", "ke", "se", "par"}
    answer_terms = [t for t in tokenize(answer) if t not in stop]
    if not answer_terms:
        return 0.0
    source_terms = set()
    for text in source_texts:
        source_terms.update(tokenize(text))
    grounded = sum(1 for t in answer_terms if t in source_terms)
    return grounded / len(answer_terms)


def answer_relevance(question: str, answer: str) -> float:
    q = set(tokenize(question))
    a = set(tokenize(answer))
    return len(q & a) / len(q) if q else 0.0


@dataclass
class BenchmarkCase:
    question: str
    relevant_doc_ids: set[str]


# Built-in benchmark over data/sample/. Relevant = the document that
# actually contains the answer.
BENCHMARK: list[BenchmarkCase] = [
    BenchmarkCase("What is attention in transformers and how does it work?",
                  {"transformers-and-attention"}),
    BenchmarkCase("How does hybrid retrieval combine BM25 and dense embeddings?",
                  {"hybrid-retrieval-and-rag"}),
    BenchmarkCase("What is the difference between RNN, LSTM and GRU?",
                  {"sequence-models-rnn-lstm"}),
    BenchmarkCase("University mein quiz kab hoga aur attendance kitni chahiye?",
                  {"university-guide-roman-urdu"}),
    BenchmarkCase("RAG mein citations kyun zaroori hain?",
                  {"hybrid-retrieval-and-rag", "university-guide-roman-urdu"}),
    BenchmarkCase("Naive Bayes classifier text classification mein kaise kaam karta hai?",
                  {"classical-nlp-baselines"}),
    BenchmarkCase("What does BERT fine-tuning involve?",
                  {"transformers-and-attention"}),
    BenchmarkCase("Final year project ki deadline kya hai?",
                  {"university-guide-roman-urdu"}),
]


def run_benchmark(retriever: HybridRetriever, k: int = 5) -> dict:
    engine = RagEngine(retriever)
    rows = []
    for case in BENCHMARK:
        results = retriever.search(case.question, top_k=k)
        retrieved_doc_ids = [r.chunk.doc_id for r in results]
        rag = engine.answer(case.question, top_k=k)
        rows.append({
            "question": case.question,
            "recall_at_k": round(recall_at_k(retrieved_doc_ids,
                                             case.relevant_doc_ids, k), 4),
            "reciprocal_rank": round(reciprocal_rank(
                retrieved_doc_ids, case.relevant_doc_ids), 4),
            "ndcg_at_k": round(ndcg_at_k(retrieved_doc_ids,
                                         case.relevant_doc_ids, k), 4),
            "faithfulness": round(faithfulness(
                rag.answer, [r.chunk.text for r in rag.sources]), 4),
            "answer_relevance": round(answer_relevance(
                case.question, rag.answer), 4),
            "abstained": rag.abstained,
            "top_doc": retrieved_doc_ids[0] if retrieved_doc_ids else None,
        })
    def mean(key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0
    return {
        "k": k,
        "cases": len(rows),
        "dense_backend": retriever.dense_backend,
        "mean_recall_at_k": mean("recall_at_k"),
        "mrr": mean("reciprocal_rank"),
        "mean_ndcg_at_k": mean("ndcg_at_k"),
        "mean_faithfulness": mean("faithfulness"),
        "mean_answer_relevance": mean("answer_relevance"),
        "rows": rows,
    }
