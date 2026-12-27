"""Text classification: classical baselines (Naive Bayes, ANN/MLP) measured
properly, plus Transformer tasks (sentiment, NER, summarization) with
graceful offline fallbacks.

The point of this module is comparison. The same labeled dataset is fed to:
  * Multinomial Naive Bayes  — the classic probabilistic baseline
  * MLP (a feed-forward ANN) — the neural baseline on TF-IDF features
  * a fine-tuned BERT        — see scripts/train_bert_classifier.py
  * an LSTM                  — see scripts/train_lstm_classifier.py
so accuracy/F1 differences are measured, not asserted.
"""

from __future__ import annotations

from dataclasses import dataclass

from .text import normalize_text, split_sentences, tokenize

# Small built-in labeled dataset (English + Roman Urdu) so classification
# demos and tests run with zero downloads. Real projects would load a
# proper corpus; scripts/ show how.
SENTIMENT_DATA: list[tuple[str, str]] = [
    ("I love this project, the results are excellent and fast", "positive"),
    ("This is amazing work, very impressive and helpful", "positive"),
    ("Great experience, the team was supportive and kind", "positive"),
    ("The new feature is wonderful and easy to use", "positive"),
    ("Bohat acha kaam hai, mujhe ye project pasand aya", "positive"),
    ("Zabardast result mila, main bohat khush hoon", "positive"),
    ("Ye service bohat behtareen hai, shukriya", "positive"),
    ("I am happy with the quality, highly recommended", "positive"),
    ("The presentation went perfectly, everyone appreciated it", "positive"),
    ("Excellent support, my problem was solved quickly", "positive"),
    ("This is terrible, the app crashes every time", "negative"),
    ("I hate the slow performance and constant errors", "negative"),
    ("Worst experience ever, completely disappointed", "negative"),
    ("The service is bad and the staff was rude", "negative"),
    ("Ye bohat bura hai, bilkul pasand nahi aya", "negative"),
    ("Bohat kharab quality hai, paisay zaya ho gaye", "negative"),
    ("Mujhe ye bilkul acha nahi laga, bohat sust hai", "negative"),
    ("The product broke in one day, very poor quality", "negative"),
    ("Awful update, everything stopped working", "negative"),
    ("I am angry about the delay and the bad communication", "negative"),
    ("The meeting is scheduled for tomorrow at ten", "neutral"),
    ("Please send the report by Friday evening", "neutral"),
    ("The library opens at nine in the morning", "neutral"),
    ("Kal university mein class hogi, waqt par ana", "neutral"),
    ("Report kal tak bhej dena, meeting teen bajay hai", "neutral"),
    ("The document contains twelve pages and three tables", "neutral"),
    ("Bus station se university tak bees minute lagtay hain", "neutral"),
    ("The file was uploaded to the shared drive yesterday", "neutral"),
    ("Aaj mausam normal hai, na garam na thanda", "neutral"),
    ("The course has four assignments and one final exam", "neutral"),
    # --- additional unique examples (English + Roman Urdu) ---
    ("The workshop was fantastic and I learned a lot", "positive"),
    ("Superb quality and the price is very reasonable", "positive"),
    ("I really enjoyed the movie, the acting was brilliant", "positive"),
    ("The hotel room was clean, comfortable and beautiful", "positive"),
    ("She gave a wonderful presentation and everyone clapped", "positive"),
    ("This phone camera is excellent in low light", "positive"),
    ("The food tasted delicious and the service was friendly", "positive"),
    ("I am grateful for the amazing help and support", "positive"),
    ("The course material is clear, useful and well organized", "positive"),
    ("Winning the competition made the whole team very happy", "positive"),
    ("Aaj ka din bohat acha guzra, doston ke saath maza aya", "positive"),
    ("Teacher ne bohat achi tarah samjhaya, sab samajh agaya", "positive"),
    ("Ye laptop bohat tez hai aur battery bhi zabardast hai", "positive"),
    ("Khana bohat mazay ka tha, sab ne tareef ki", "positive"),
    ("Mujhe apni nayi job bohat pasand hai", "positive"),
    ("Result dekh kar bohat khushi hui, mehnat rang lai", "positive"),
    ("The update fixed every bug, now it works perfectly", "positive"),
    ("Beautiful design, smooth performance, I recommend it", "positive"),
    ("The concert was unforgettable and the crowd loved it", "positive"),
    ("Great value for money, I will buy again", "positive"),
    ("The train was delayed for hours and nobody helped us", "negative"),
    ("This software is buggy, slow and frustrating to use", "negative"),
    ("The food was cold and tasted horrible", "negative"),
    ("I regret buying this, it stopped working in a week", "negative"),
    ("The lecture was boring and confusing, I learned nothing", "negative"),
    ("Customer support ignored my complaint completely", "negative"),
    ("The room was dirty and the bed was uncomfortable", "negative"),
    ("Traffic was terrible and I missed my flight", "negative"),
    ("The exam was unfair and the questions were unclear", "negative"),
    ("He was rude and unhelpful during the whole meeting", "negative"),
    ("Aaj bohat bura din tha, sab kaam kharab ho gaya", "negative"),
    ("Ye mobile bohat sust hai, har waqt hang ho jata hai", "negative"),
    ("Khana bilkul mazay ka nahi tha, paisay barbaad hue", "negative"),
    ("Teacher ka lecture samajh nahi aya, bohat mushkil tha", "negative"),
    ("Mujhe is service se bohat mayoosi hui", "negative"),
    ("Bijli bar bar ja rahi hai, kaam ruk gaya hai", "negative"),
    ("The website crashed and I lost all my work", "negative"),
    ("Poor packaging, the item arrived broken and useless", "negative"),
    ("I dislike the new design, it looks ugly and cluttered", "negative"),
    ("The battery drains fast and charging is very slow", "negative"),
    ("The seminar starts at eleven in the main hall", "neutral"),
    ("She submitted the assignment before the deadline", "neutral"),
    ("The train arrives at the station at six thirty", "neutral"),
    ("Our office is located on the third floor", "neutral"),
    ("The book has three hundred pages and ten chapters", "neutral"),
    ("He travels to Lahore every month for work", "neutral"),
    ("The committee will announce the schedule next week", "neutral"),
    ("Please bring your identity card for verification", "neutral"),
    ("The shop closes at nine and opens at ten", "neutral"),
    ("Students must register for the course online", "neutral"),
    ("Kal subah das bajay meeting hai conference room mein", "neutral"),
    ("Us ne apni assignment waqt par jama karwa di", "neutral"),
    ("Library ki teesri manzil par computer lab hai", "neutral"),
    ("Bus har pandrah minute baad station se chalti hai", "neutral"),
    ("Exam ka schedule notice board par lag gaya hai", "neutral"),
    ("Wo har roz subah saat bajay university jata hai", "neutral"),
    ("Document mein paanch sections aur do tables hain", "neutral"),
    ("Office ka waqt subah nau se shaam paanch tak hai", "neutral"),
    ("The package will be delivered within three days", "neutral"),
    ("Registration form mein naam aur pata likhna hai", "neutral"),
]


@dataclass
class ClassificationReport:
    model: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    labels: list[str]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "accuracy": round(self.accuracy, 4),
            "precision_macro": round(self.precision_macro, 4),
            "recall_macro": round(self.recall_macro, 4),
            "f1_macro": round(self.f1_macro, 4),
            "labels": self.labels,
            "confusion_matrix": self.confusion_matrix,
        }


def _pipeline(model_name: str):
    """Word n-grams + character n-grams. Character features matter for
    Roman Urdu, where spelling varies ("acha", "achaa", "achha") and word
    forms share stems that exact word matching misses."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    if model_name == "naive_bayes":
        from sklearn.naive_bayes import MultinomialNB
        clf = MultinomialNB(alpha=0.1)
    elif model_name == "ann_mlp":
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800,
                            random_state=42)
    else:
        raise ValueError(f"Unknown model '{model_name}'")
    features = FeatureUnion([
        ("word", TfidfVectorizer(tokenizer=tokenize, lowercase=False,
                                 ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([("features", features), ("clf", clf)])


def train_and_evaluate(model_name: str = "naive_bayes",
                       data: list[tuple[str, str]] | None = None) -> ClassificationReport:
    """Honest metrics via stratified 5-fold cross-validation.

    The built-in dataset is small (90 examples), so a single train/test
    split would be mostly luck. Cross-validation trains on 4/5 and tests
    on the held-out 1/5 five times; every example is tested exactly once
    by a model that never saw it, and the confusion matrix aggregates
    those out-of-fold predictions.
    """
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    data = data or SENTIMENT_DATA
    texts = [t for t, _ in data]
    labels = [label for _, label in data]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(_pipeline(model_name), texts, labels, cv=cv)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, pred, average="macro", zero_division=0)
    label_order = sorted(set(labels))
    cm = confusion_matrix(labels, pred, labels=label_order)
    return ClassificationReport(
        model=model_name,
        accuracy=float(accuracy_score(labels, pred)),
        precision_macro=float(precision),
        recall_macro=float(recall),
        f1_macro=float(f1),
        labels=label_order,
        confusion_matrix=cm.astype(int).tolist(),
    )


class TextClassifier:
    """Trained-once classifier for live prediction (API / CLI)."""

    def __init__(self, model_name: str = "naive_bayes",
                 data: list[tuple[str, str]] | None = None):
        self.model_name = model_name
        data = data or SENTIMENT_DATA
        self.pipe = _pipeline(model_name)
        self.pipe.fit([t for t, _ in data], [label for _, label in data])

    def predict(self, text: str) -> dict:
        label = str(self.pipe.predict([text])[0])
        proba = {}
        if hasattr(self.pipe, "predict_proba"):
            probs = self.pipe.predict_proba([text])[0]
            proba = {str(c): round(float(p), 4)
                     for c, p in zip(self.pipe.classes_, probs)}
        return {"text": text, "label": label, "probabilities": proba,
                "model": self.model_name}


# --------------------------------------------------------------------------
# Transformer tasks with offline fallbacks. If `transformers` + a model are
# available they are used; otherwise a transparent rule-based fallback runs
# and the result says so (`backend` field) — never a silent fake.
# --------------------------------------------------------------------------

_POSITIVE = {"love", "excellent", "amazing", "great", "wonderful", "happy",
             "best", "acha", "zabardast", "behtareen", "khush", "pasand"}
_NEGATIVE = {"hate", "terrible", "worst", "bad", "awful", "poor", "angry",
             "bura", "kharab", "sust", "disappointed"}


def _try_pipeline(task: str, model: str | None):
    try:
        from transformers import pipeline
        return pipeline(task, model=model) if model else pipeline(task)
    except Exception:
        return None


def transformer_sentiment(text: str, model: str | None = None) -> dict:
    pipe = _try_pipeline("sentiment-analysis", model)
    if pipe is not None:
        result = pipe(text[:512])[0]
        return {"label": result["label"].lower(),
                "score": round(float(result["score"]), 4),
                "backend": "transformers"}
    tokens = set(tokenize(text))
    pos, neg = len(tokens & _POSITIVE), len(tokens & _NEGATIVE)
    if "nahi" in tokens and pos:  # Roman Urdu negation flips praise
        pos, neg = 0, neg + pos
    label = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    total = max(1, pos + neg)
    return {"label": label, "score": round(max(pos, neg) / total, 4),
            "backend": "lexicon-fallback (install transformers for the model)"}


def named_entities(text: str, model: str | None = None) -> dict:
    pipe = _try_pipeline("ner", model)
    if pipe is not None:
        ents = [{"text": e["word"], "type": e["entity_group"] if "entity_group" in e else e["entity"],
                 "score": round(float(e["score"]), 4)}
                for e in pipe(text)]
        return {"entities": ents, "backend": "transformers"}
    # Fallback: capitalized multi-word sequences (person/org/place shaped).
    import re
    found = re.findall(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*\b", normalize_text(text))
    stop = {"The", "This", "I", "It", "A", "An"}
    entities = [{"text": f, "type": "PROPER_NOUN", "score": None}
                for f in dict.fromkeys(found) if f not in stop]
    return {"entities": entities,
            "backend": "capitalization-fallback (install transformers for NER model)"}


def summarize(text: str, max_sentences: int = 3,
              model: str | None = None) -> dict:
    pipe = _try_pipeline("summarization", model)
    if pipe is not None and len(text) > 200:
        out = pipe(text[:3000], max_length=130, min_length=30,
                   do_sample=False)[0]["summary_text"]
        return {"summary": out, "backend": "transformers"}
    # Extractive fallback: score sentences by term frequency centrality.
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return {"summary": " ".join(sentences), "backend": "extractive-fallback"}
    from collections import Counter
    freq = Counter(tokenize(text))
    scored = sorted(
        enumerate(sentences),
        key=lambda pair: -sum(freq[t] for t in set(tokenize(pair[1])))
        / max(1, len(tokenize(pair[1]))))
    chosen = sorted(idx for idx, _ in scored[:max_sentences])
    return {"summary": " ".join(sentences[i] for i in chosen),
            "backend": "extractive-fallback"}
