"""Hybrid retrieval: BM25 (sparse, from scratch) + dense embeddings,
fused with Reciprocal Rank Fusion (RRF), with optional cross-encoder
reranking.

Why hybrid? BM25 is unbeatable at exact terms (names, codes, rare words)
but blind to synonyms. Dense embeddings capture meaning ("car" ~ "vehicle")
but can miss exact identifiers. Production RAG systems run both and fuse
the rankings — RRF is the standard fusion because it needs no score
calibration between the two very different score scales.

Dense backend selection (automatic, graceful):
  1. sentence-transformers model, if installed (true semantic embeddings)
  2. TF-IDF vectors from scikit-learn (offline fallback, still strong)
Both expose the same cosine-similarity interface, so the rest of the
platform never cares which one is active. `dense_backend` reports which.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .text import Chunk, tokenize


@dataclass
class SearchResult:
    chunk: Chunk
    score: float                 # fused RRF score (or reranker score)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float = 0.0
    dense_score: float = 0.0

    @property
    def citation(self) -> str:
        return self.chunk.citation


class BM25Index:
    """Okapi BM25 implemented from scratch (k1=1.5, b=0.75 defaults).

    score(q, d) = sum over query terms of
        IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
    with the Robertson IDF: ln(1 + (N - df + 0.5) / (df + 0.5)).
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(chunks) else 0.0
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}
        self.term_freqs = [Counter(t) for t in self.doc_tokens]

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.chunks))
        if not q_terms or not len(self.chunks):
            return out
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.term_freqs):
                tf = tf_map.get(term, 0)
                if tf:
                    denom = tf + self.k1 * (
                        1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                    out[i] += idf * tf * (self.k1 + 1) / denom
        return out


class TfidfDenseIndex:
    """Offline dense fallback: L2-normalized TF-IDF vectors + cosine."""

    backend_name = "tfidf-fallback"

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, sublinear_tf=True,
            ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [c.text for c in chunks]) if chunks else None

    def scores(self, query: str) -> np.ndarray:
        if self.matrix is None:
            return np.zeros(0)
        q = self.vectorizer.transform([query])
        # Rows and query are L2-normalized by TfidfVectorizer, so the dot
        # product IS the cosine similarity.
        return np.asarray((self.matrix @ q.T).todense()).ravel()


class SentenceTransformerIndex:
    """True semantic embeddings via sentence-transformers (optional)."""

    backend_name = "sentence-transformers"

    def __init__(self, chunks: list[Chunk],
                 model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            [c.text for c in chunks], normalize_embeddings=True,
            show_progress_bar=False) if chunks else np.zeros((0, 384))

    def scores(self, query: str) -> np.ndarray:
        if not len(self.chunks):
            return np.zeros(0)
        q = self.model.encode([query], normalize_embeddings=True,
                              show_progress_bar=False)[0]
        return self.embeddings @ q


def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = 60,
) -> dict[int, float]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)), rank 1-based.
    k=60 is the value from the original Cormack et al. (2009) paper."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return fused


def _ranking(scores: np.ndarray, top_n: int) -> list[int]:
    order = np.argsort(-scores)
    return [int(i) for i in order[:top_n] if scores[i] > 0]


class HybridRetriever:
    """BM25 + dense retrieval fused with RRF; optional cross-encoder rerank.

    >>> retriever = HybridRetriever(chunks)
    >>> results = retriever.search("transformers mein attention kya hai?", top_k=3)
    """

    def __init__(self, chunks: list[Chunk], use_sentence_transformers: bool = True,
                 reranker_model: str | None = None):
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.dense = self._build_dense(use_sentence_transformers)
        self.dense_backend = self.dense.backend_name
        self._reranker = None
        self._reranker_model = reranker_model

    def _build_dense(self, prefer_st: bool):
        if prefer_st:
            try:
                return SentenceTransformerIndex(self.chunks)
            except Exception:
                pass  # not installed / no model cache -> offline fallback
        return TfidfDenseIndex(self.chunks)

    def _get_reranker(self):
        if self._reranker is None and self._reranker_model:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self._reranker_model)
        return self._reranker

    def search(self, query: str, top_k: int = 5,
               candidate_pool: int = 20) -> list[SearchResult]:
        if not self.chunks or not query.strip():
            return []
        bm25_scores = self.bm25.scores(query)
        dense_scores = self.dense.scores(query)
        bm25_ranking = _ranking(bm25_scores, candidate_pool)
        dense_ranking = _ranking(dense_scores, candidate_pool)
        fused = reciprocal_rank_fusion([bm25_ranking, dense_ranking])
        if not fused:
            return []
        bm25_pos = {idx: r + 1 for r, idx in enumerate(bm25_ranking)}
        dense_pos = {idx: r + 1 for r, idx in enumerate(dense_ranking)}
        ordered = sorted(fused.items(), key=lambda kv: -kv[1])

        # Optional cross-encoder reranking of the fused shortlist: the
        # cross-encoder reads query+chunk together (much more accurate,
        # too slow for the full corpus, perfect for ~20 candidates).
        reranker = None
        try:
            reranker = self._get_reranker()
        except Exception:
            reranker = None
        if reranker is not None:
            shortlist = [idx for idx, _ in ordered[:candidate_pool]]
            pairs = [(query, self.chunks[i].text) for i in shortlist]
            rerank_scores = reranker.predict(pairs)
            ordered = sorted(zip(shortlist, rerank_scores),
                               key=lambda kv: -float(kv[1]))

        results = []
        for idx, score in ordered[:top_k]:
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=float(score),
                bm25_rank=bm25_pos.get(idx),
                dense_rank=dense_pos.get(idx),
                bm25_score=float(bm25_scores[idx]),
                dense_score=float(dense_scores[idx]),
            ))
        return results
