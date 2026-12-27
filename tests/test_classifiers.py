from nlp_rag.classifiers import (TextClassifier, named_entities, summarize,
                                 train_and_evaluate, transformer_sentiment)


def test_naive_bayes_beats_chance():
    report = train_and_evaluate("naive_bayes")
    assert report.accuracy > 0.55
    assert 0 <= report.f1_macro <= 1
    assert len(report.confusion_matrix) == 3
    assert sum(sum(row) for row in report.confusion_matrix) > 0


def test_ann_mlp_trains_and_evaluates():
    report = train_and_evaluate("ann_mlp")
    assert report.accuracy > 0.5
    assert report.labels == ["negative", "neutral", "positive"]


def test_classifier_predicts_roman_urdu_sentiment():
    clf = TextClassifier("naive_bayes")
    result = clf.predict("bohat acha kaam hai, zabardast result mila")
    assert result["label"] == "positive"
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.01


def test_sentiment_fallback_handles_negation():
    result = transformer_sentiment("ye bilkul acha nahi hai")
    assert result["label"] in {"negative", "neutral"}
    assert "backend" in result


def test_ner_fallback_finds_proper_nouns():
    result = named_entities("Abdullah Ahmed studies at University of Management and Technology in Lahore.")
    texts = [e["text"] for e in result["entities"]]
    assert any("Abdullah" in t for t in texts)


def test_extractive_summary_shortens_text():
    text = ("Transformers use self-attention to model token relationships. "
            "Attention scores come from queries and keys. "
            "BERT is pretrained with masked language modeling. "
            "Fine-tuning adapts BERT to downstream tasks. "
            "RAG grounds language models in retrieved documents. "
            "Citations make RAG answers verifiable.")
    result = summarize(text, max_sentences=2)
    assert result["summary"]
    assert len(result["summary"]) < len(text)
