from nlp_rag.text import (Document, chunk_document, detect_language,
                          normalize_text, split_sentences, tokenize)


def test_normalize_urdu_variants():
    # Arabic Yeh/Kaf should canonicalize to Urdu forms.
    assert normalize_text("يونيورسٹي") == normalize_text("یونیورسٹی")


def test_tokenize_roman_urdu_variants():
    assert tokenize("Mujhy nahi pata, main ghar mein hoon") == \
        tokenize("mujhe nahin pata, mein ghar me hoon")


def test_tokenize_keeps_urdu_script():
    tokens = tokenize("مجھے یونیورسٹی جانا ہے")
    assert len(tokens) == 4


def test_split_sentences_english_and_urdu():
    assert len(split_sentences("Hello world. How are you? Fine!")) == 3
    assert len(split_sentences("آپ کیسے ہیں؟ میں ٹھیک ہوں۔")) == 2


def test_detect_language():
    assert detect_language("The transformer uses attention") == "en"
    assert detect_language("mujhe university jana hai aur kaam bhi hai") == "roman-urdu"
    assert detect_language("مجھے یونیورسٹی جانا ہے") == "ur"


def test_chunking_metadata_and_ids():
    doc = Document(doc_id="notes", source="notes.md",
                   text="# Section A\n" + "Sentence one is here. " * 40 +
                        "\n# Section B\nFinal sentence.")
    chunks = chunk_document(doc, max_chars=300, overlap_chars=80)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "notes#c0"
    assert chunks[0].citation == "[notes#c0]"
    assert chunks[0].section == "Section A"
    assert chunks[-1].section == "Section B"
    assert all(len(c.text) <= 300 + 80 for c in chunks)


def test_chunking_overlap_carries_context():
    sentences = [f"This is sentence number {i} with some content." for i in range(20)]
    doc = Document(doc_id="d", text=" ".join(sentences))
    chunks = chunk_document(doc, max_chars=200, overlap_chars=90)
    # Consecutive chunks should share at least one sentence (the overlap).
    shared = set(split_sentences(chunks[0].text)) & set(split_sentences(chunks[1].text))
    assert shared


def test_chunking_rejects_bad_params():
    doc = Document(doc_id="d", text="hello")
    try:
        chunk_document(doc, max_chars=100, overlap_chars=100)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
