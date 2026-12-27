"""FastAPI service.

Endpoints:
  GET  /health     service + index status
  POST /ingest     add a document (text) to the in-memory index
  POST /query      ask a question -> grounded RAG answer with citations
  POST /classify   sentiment classification (Naive Bayes / ANN / Transformer)
  POST /summarize  summarize text (Transformer if available, else extractive)
  POST /entities   named-entity recognition
  GET  /benchmark  run the built-in retrieval/RAG benchmark

Run:  uvicorn nlp_rag.api:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .classifiers import TextClassifier, named_entities, summarize, transformer_sentiment
from .evaluation import run_benchmark
from .ingest import document_from_text, load_directory
from .rag import RagEngine
from .retrieval import HybridRetriever
from .text import Chunk, chunk_document

app = FastAPI(
    title="Advanced Multilingual NLP & Hybrid RAG Platform",
    description="Hybrid BM25 + dense retrieval, grounded RAG with citations, "
                "Transformer NLP tasks, English + Roman Urdu + Urdu script.",
    version="1.0.0",
)

_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


class IndexState:
    """In-memory index. Rebuilt whenever a document is ingested."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.retriever: HybridRetriever | None = None
        self.engine: RagEngine | None = None
        self.classifiers: dict[str, TextClassifier] = {}

    def rebuild(self) -> None:
        self.retriever = HybridRetriever(self.chunks)
        self.engine = RagEngine(self.retriever)

    def add_document(self, doc) -> int:
        new_chunks = chunk_document(doc)
        # Replace any previous version of the same document.
        self.chunks = [c for c in self.chunks if c.doc_id != doc.doc_id]
        self.chunks.extend(new_chunks)
        self.rebuild()
        return len(new_chunks)

    def classifier(self, model: str) -> TextClassifier:
        if model not in self.classifiers:
            self.classifiers[model] = TextClassifier(model)
        return self.classifiers[model]


state = IndexState()


def _load_samples() -> None:
    if _SAMPLE_DIR.is_dir():
        for doc in load_directory(_SAMPLE_DIR):
            state.chunks.extend(chunk_document(doc))
    state.rebuild()


_load_samples()


class IngestRequest(BaseModel):
    doc_id: str = Field(..., examples=["my-notes"])
    text: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1,
                          examples=["RAG mein citations kyun zaroori hain?"])
    top_k: int = Field(5, ge=1, le=20)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    model: str = Field("naive_bayes",
                       description="naive_bayes | ann_mlp | transformer")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len({c.doc_id for c in state.chunks}),
        "chunks": len(state.chunks),
        "dense_backend": state.retriever.dense_backend if state.retriever else None,
        "answer_mode": state.engine.llm.provider if state.engine else None,
    }


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    try:
        doc = document_from_text(req.text, req.doc_id, source="api")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    count = state.add_document(doc)
    return {"doc_id": doc.doc_id, "chunks_indexed": count,
            "total_chunks": len(state.chunks)}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    if state.engine is None or not state.chunks:
        raise HTTPException(status_code=409, detail="Index is empty; ingest documents first")
    return state.engine.answer(req.question, top_k=req.top_k).to_dict()


@app.post("/classify")
def classify(req: TextRequest) -> dict:
    if req.model == "transformer":
        return {"text": req.text, **transformer_sentiment(req.text)}
    if req.model not in {"naive_bayes", "ann_mlp"}:
        raise HTTPException(status_code=422,
                            detail="model must be naive_bayes, ann_mlp or transformer")
    return state.classifier(req.model).predict(req.text)


@app.post("/summarize")
def summarize_text(req: TextRequest) -> dict:
    return summarize(req.text)


@app.post("/entities")
def entities(req: TextRequest) -> dict:
    return named_entities(req.text)


@app.get("/benchmark")
def benchmark(k: int = 5) -> dict:
    if state.retriever is None:
        raise HTTPException(status_code=409, detail="Index is empty")
    return run_benchmark(state.retriever, k=k)
