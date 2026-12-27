"""Bidirectional LSTM text-classification baseline (PyTorch).

The sequence-model entry in the comparison: Naive Bayes vs ANN/MLP vs
BiLSTM vs fine-tuned BERT. Architecture: learned token embeddings ->
bidirectional LSTM -> mean+max pooling over time -> dropout -> linear head.

Requires optional extras:  pip install -e ".[transformers]"  (brings torch)
Usage:  python scripts/train_lstm_classifier.py --epochs 15
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlp_rag.classifiers import SENTIMENT_DATA  # noqa: E402
from nlp_rag.text import tokenize  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="models/lstm-sentiment.pt")
    args = parser.parse_args()

    try:
        import torch
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split
        from torch import nn
    except ImportError as exc:
        print("Missing optional dependencies (torch). Install with:\n"
              '  pip install -e ".[transformers]"\n'
              f"({exc})", file=sys.stderr)
        return 2

    torch.manual_seed(42)
    labels = sorted({label for _, label in SENTIMENT_DATA})
    label2id = {label: i for i, label in enumerate(labels)}
    vocab = {"<pad>": 0, "<unk>": 1}
    for text, _ in SENTIMENT_DATA:
        for tok in tokenize(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    max_len = 32

    def encode(text: str) -> list[int]:
        ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    x = [encode(t) for t, _ in SENTIMENT_DATA]
    y = [label2id[label] for _, label in SENTIMENT_DATA]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42, stratify=y)

    class BiLSTMClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(len(vocab), args.embed_dim,
                                          padding_idx=0)
            self.lstm = nn.LSTM(args.embed_dim, args.hidden_dim,
                                bidirectional=True, batch_first=True)
            self.dropout = nn.Dropout(0.3)
            self.head = nn.Linear(args.hidden_dim * 4, len(labels))

        def forward(self, ids):
            embedded = self.embedding(ids)
            out, _ = self.lstm(embedded)          # (batch, time, 2*hidden)
            mean_pool = out.mean(dim=1)
            max_pool = out.max(dim=1).values
            features = torch.cat([mean_pool, max_pool], dim=1)
            return self.head(self.dropout(features))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BiLSTMClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    x_train_t = torch.tensor(x_train, dtype=torch.long, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    x_test_t = torch.tensor(x_test, dtype=torch.long, device=device)

    batch = 16
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x_train_t), device=device)
        total_loss = 0.0
        for i in range(0, len(x_train_t), batch):
            idx = perm[i:i + batch]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train_t[idx]), y_train_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss) * len(idx)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{args.epochs} "
                  f"loss={total_loss / len(x_train_t):.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(x_test_t).argmax(dim=1).cpu().tolist()
    metrics = {
        "model": "bilstm",
        "vocab_size": len(vocab),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
        "labels": labels,
        "device": device,
    }
    print(json.dumps(metrics, indent=2))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                "labels": labels, "metrics": metrics}, args.output)
    print(f"Saved model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
