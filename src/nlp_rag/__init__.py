"""Advanced Multilingual NLP & Hybrid RAG Document Intelligence Platform.

English + Roman Urdu + Urdu script. Hybrid BM25 + dense retrieval with
Reciprocal Rank Fusion, grounded RAG answers with citations and
abstention, Transformer NLP tasks, and measured classical baselines.
"""

from .ingest import document_from_text, load_directory, load_file
from .rag import RagAnswer, RagEngine
from .retrieval import HybridRetriever, SearchResult
from .text import Chunk, Document, chunk_document, normalize_text, tokenize

__version__ = "1.0.0"

__all__ = [
    "Chunk", "Document", "HybridRetriever", "RagAnswer", "RagEngine",
    "SearchResult", "chunk_document", "document_from_text", "load_directory",
    "load_file", "normalize_text", "tokenize",
]
