"""Fine-tune a BERT-family model for text classification (Hugging Face).

This is the Transformer entry in the model comparison:
Naive Bayes vs ANN/MLP vs LSTM vs fine-tuned BERT, same data, same metrics.

Requires optional extras:  pip install -e ".[transformers]"
Usage:
  python scripts/train_bert_classifier.py \
      --model bert-base-multilingual-cased --epochs 3 --output models/bert-sentiment

Multilingual BERT is the default because the dataset mixes English and
Roman Urdu. For Urdu-script text, `bert-base-multilingual-cased` or an
Urdu-specific checkpoint (e.g. from the Hugging Face Hub) both work.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlp_rag.classifiers import SENTIMENT_DATA  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bert-base-multilingual-cased")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output", default="models/bert-sentiment")
    args = parser.parse_args()

    try:
        import numpy as np
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer, Trainer, TrainingArguments)
    except ImportError as exc:
        print("Missing optional dependencies. Install with:\n"
              '  pip install -e ".[transformers]"\n'
              f"({exc})", file=sys.stderr)
        return 2

    labels = sorted({label for _, label in SENTIMENT_DATA})
    label2id = {label: i for i, label in enumerate(labels)}
    texts = [t for t, _ in SENTIMENT_DATA]
    y = [label2id[label] for _, label in SENTIMENT_DATA]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.3, random_state=42, stratify=y)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def encode(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length",
                         max_length=128)

    train_ds = Dataset.from_dict({"text": x_train, "label": y_train}).map(encode, batched=True)
    test_ds = Dataset.from_dict({"text": x_test, "label": y_test}).map(encode, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels),
        id2label={i: label for label, i in label2id.items()},
        label2id=label2id)

    def compute_metrics(eval_pred):
        logits, gold = eval_pred
        pred = np.argmax(logits, axis=1)
        return {"accuracy": accuracy_score(gold, pred),
                "f1_macro": f1_score(gold, pred, average="macro")}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.lr,
            eval_strategy="epoch",
            save_strategy="no",
            report_to=[],
            seed=42,
        ),
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(json.dumps({"model": args.model, "labels": labels,
                      "eval": metrics}, indent=2))
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved fine-tuned model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
