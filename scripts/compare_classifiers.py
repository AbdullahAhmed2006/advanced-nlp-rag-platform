"""Compare classical baselines on identical splits/metrics.

Usage: python scripts/compare_classifiers.py
For the full comparison add:
  python scripts/train_lstm_classifier.py     (BiLSTM, needs torch)
  python scripts/train_bert_classifier.py     (BERT, needs transformers)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlp_rag.classifiers import train_and_evaluate  # noqa: E402


def main() -> int:
    for model in ("naive_bayes", "ann_mlp"):
        print(json.dumps(train_and_evaluate(model).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
