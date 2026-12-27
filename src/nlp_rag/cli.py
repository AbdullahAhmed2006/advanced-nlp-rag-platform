"""Command-line interface.

Examples:
  python -m nlp_rag.cli demo
  python -m nlp_rag.cli query "RAG mein citations kyun zaroori hain?"
  python -m nlp_rag.cli query --data ./my-docs "What is attention?"
  python -m nlp_rag.cli classify "ye project bohat zabardast hai"
  python -m nlp_rag.cli benchmark
  python -m nlp_rag.cli compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifiers import TextClassifier, train_and_evaluate
from .evaluation import run_benchmark
from .ingest import load_directory
from .rag import RagEngine
from .retrieval import HybridRetriever
from .text import chunk_document

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "sample"


def build_engine(data_dir: str | Path) -> RagEngine:
    docs = load_directory(data_dir)
    if not docs:
        raise SystemExit(f"No supported documents found in {data_dir}")
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    retriever = HybridRetriever(chunks)
    print(f"Indexed {len(docs)} documents / {len(chunks)} chunks "
          f"(dense backend: {retriever.dense_backend})", file=sys.stderr)
    return RagEngine(retriever)


def _print_answer(engine: RagEngine, question: str, top_k: int = 5) -> None:
    result = engine.answer(question, top_k=top_k)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")
    print(f"   citations={result.citations} confidence={result.confidence} "
          f"mode={result.mode} abstained={result.abstained}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nlp-rag", description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help="Directory of .txt/.md/.pdf documents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run demo questions over the sample corpus")
    q = sub.add_parser("query", help="Ask one question")
    q.add_argument("question")
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--json", action="store_true")
    c = sub.add_parser("classify", help="Sentiment classification")
    c.add_argument("text")
    c.add_argument("--model", default="naive_bayes",
                   choices=["naive_bayes", "ann_mlp"])
    sub.add_parser("benchmark", help="Run retrieval/RAG benchmark")
    sub.add_parser("compare", help="Compare Naive Bayes vs ANN baselines")
    s = sub.add_parser("summarize", help="Summarize a text file")
    s.add_argument("file")

    args = parser.parse_args(argv)

    if args.command == "classify":
        print(json.dumps(TextClassifier(args.model).predict(args.text),
                         indent=2, ensure_ascii=False))
        return 0
    if args.command == "compare":
        for model in ("naive_bayes", "ann_mlp"):
            print(json.dumps(train_and_evaluate(model).to_dict(), indent=2))
        return 0
    if args.command == "summarize":
        from .classifiers import summarize
        text = Path(args.file).read_text(encoding="utf-8")
        print(json.dumps(summarize(text), indent=2, ensure_ascii=False))
        return 0

    engine = build_engine(args.data)
    if args.command == "demo":
        for question in [
            "What is attention in transformers and how does it work?",
            "RAG mein citations kyun zaroori hain?",
            "University mein attendance kitni chahiye?",
            "What is the capital of France?",  # not in corpus -> abstains
        ]:
            _print_answer(engine, question)
        return 0
    if args.command == "query":
        if args.json:
            print(json.dumps(engine.answer(args.question, top_k=args.top_k).to_dict(),
                             indent=2, ensure_ascii=False))
        else:
            _print_answer(engine, args.question, top_k=args.top_k)
        return 0
    if args.command == "benchmark":
        print(json.dumps(run_benchmark(engine.retriever), indent=2,
                         ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
