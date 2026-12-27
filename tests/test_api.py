from fastapi.testclient import TestClient

from nlp_rag.api import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_query_returns_cited_answer():
    resp = client.post("/query", json={
        "question": "RAG mein citations kyun zaroori hain?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"]
    assert body["sources"]


def test_ingest_then_query_new_document():
    resp = client.post("/ingest", json={
        "doc_id": "test-doc",
        "text": "The Zorblax protocol synchronizes distributed clocks "
                "using vector timestamps and gossip rounds."})
    assert resp.status_code == 200
    assert resp.json()["chunks_indexed"] >= 1
    resp = client.post("/query", json={
        "question": "How does the Zorblax protocol synchronize clocks?"})
    assert resp.status_code == 200
    assert not resp.json()["abstained"]


def test_classify_endpoint():
    resp = client.post("/classify", json={
        "text": "this is excellent and amazing work", "model": "naive_bayes"})
    assert resp.status_code == 200
    assert resp.json()["label"] == "positive"


def test_classify_rejects_unknown_model():
    resp = client.post("/classify", json={"text": "hello", "model": "magic"})
    assert resp.status_code == 422


def test_summarize_and_entities_endpoints():
    resp = client.post("/summarize", json={
        "text": "RAG grounds answers in documents. Citations verify claims. "
                "Hybrid retrieval combines BM25 and dense search."})
    assert resp.status_code == 200 and resp.json()["summary"]
    resp = client.post("/entities", json={
        "text": "Abdullah Ahmed built this in Lahore."})
    assert resp.status_code == 200 and resp.json()["entities"]
