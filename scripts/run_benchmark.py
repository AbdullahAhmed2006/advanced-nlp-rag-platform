"""Run the built-in retrieval + RAG benchmark and print a results table.

Usage: python scripts/run_benchmark.py [--data data/sample] [--k 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlp_rag.evaluation import run_benchmark  # noqa: E402
from nlp_rag.ingest import load_directory  # noqa: E402
from nlp_rag.retrieval import HybridRetriever  # noqa: E402
from nlp_rag.text import chunk_document  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(
        Path(__file__).resolve().parents[1] / "data" / "sample"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    docs = load_directory(args.data)
    chunks = [c for doc in docs for c in chunk_document(doc)]
    retriever = HybridRetriever(chunks)
    report = run_benchmark(retriever, k=args.k)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    print(f"Benchmark over {len(docs)} documents / {len(chunks)} chunks "
          f"(dense backend: {report['dense_backend']}, k={report['k']})")
    print(f"{'question':<58} {'R@k':>5} {'RR':>5} {'nDCG':>6} {'faith':>6}")
    for row in report["rows"]:
        print(f"{row['question'][:57]:<58} {row['recall_at_k']:>5} "
              f"{row['reciprocal_rank']:>5} {row['ndcg_at_k']:>6} "
              f"{row['faithfulness']:>6}")
    print(f"\nMean Recall@{report['k']}: {report['mean_recall_at_k']}   "
          f"MRR: {report['mrr']}   Mean nDCG@{report['k']}: "
          f"{report['mean_ndcg_at_k']}")
    print(f"Mean faithfulness: {report['mean_faithfulness']}   "
          f"Mean answer relevance: {report['mean_answer_relevance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
