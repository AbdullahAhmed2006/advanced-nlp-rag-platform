# Advanced Multilingual NLP & Hybrid RAG Document Intelligence Platform

An advanced, production-shaped NLP system that answers questions over your
own documents in **English, Roman Urdu, and Urdu script** — with citations
for every claim, and the honesty to say "I don't know" when the documents
don't contain the answer.

It combines the full modern NLP stack in one tested codebase:

- **Hybrid retrieval** — BM25 (implemented from scratch) + dense embeddings,
  fused with Reciprocal Rank Fusion, optional cross-encoder reranking
- **RAG generation** — grounded answers with chunk citations, confidence
  scoring, abstention, and a prompt-injection guard; works fully offline
  (extractive mode) or with a local Ollama LLM / any OpenAI-compatible API
- **Transformer NLP tasks** — sentiment, NER, summarization via Hugging Face
  pipelines, each with a transparent offline fallback
- **Classical + neural baselines, measured honestly** — Naive Bayes and an
  ANN/MLP compared with 5-fold cross-validation, plus ready-to-run
  fine-tuned **BERT** and **BiLSTM** training scripts so the
  Naive Bayes → ANN → LSTM → Transformer comparison is real code
- **Evaluation built in** — Recall@k, MRR, nDCG, faithfulness, relevance
- **FastAPI service + CLI + Docker + GitHub Actions CI + 33 passing tests**

This is project 1 (the flagship) of a planned 12-project NLP portfolio —
see [ROADMAP.md](ROADMAP.md).

---

## Why this project exists

A plain LLM hallucinates: it answers confidently even when it is wrong,
and it knows nothing about your private documents. RAG fixes both problems
by retrieving evidence first and forcing the answer to cite it. Most RAG
tutorials stop at "embed chunks, cosine search, stuff into prompt". This
platform implements the parts that separate a demo from a system:

| Demo RAG | This platform |
|---|---|
| Dense search only | BM25 + dense hybrid, RRF fusion, optional cross-encoder rerank |
| No citations | Every sentence cites a stable chunk id like `[hybrid-retrieval-and-rag#c2]` |
| Always answers | Confidence score + abstention when evidence is weak |
| Trusts retrieved text | Prompt-injection guard strips instruction-like lines from chunks |
| English only | English + Roman Urdu (with spelling-variant normalization) + Urdu script (with Arabic/Urdu character canonicalization) |
| Needs an API key | Fully offline default; Ollama/OpenAI-compatible LLM optional |
| No measurement | Benchmark with Recall@k / MRR / nDCG / faithfulness, classifier cross-validation |
| Notebook code | Packaged `src/` layout, FastAPI, CLI, Docker, CI, tests |

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[Documents<br/>.txt / .md / .pdf] --> B[Normalization<br/>Urdu variants, Roman Urdu<br/>spelling, diacritics]
        B --> C[Sentence-aware chunking<br/>overlap + section metadata<br/>stable chunk ids]
    end
    subgraph Retrieval
        C --> D[BM25 index<br/>from scratch]
        C --> E[Dense index<br/>sentence-transformers<br/>or TF-IDF fallback]
        Q[User question<br/>EN / Roman Urdu / Urdu] --> D
        Q --> E
        D --> F[Reciprocal Rank Fusion]
        E --> F
        F --> G[Optional cross-encoder<br/>reranking]
    end
    subgraph Generation
        G --> H{Confidence<br/>high enough?}
        H -- No --> I[Abstain:<br/>'I don't know']
        H -- Yes --> J[Prompt-injection guard]
        J --> K[Extractive answer<br/>offline default]
        J --> L[LLM answer<br/>Ollama / OpenAI-compatible]
        K --> M[Grounded answer<br/>with citations]
        L --> M
    end
    subgraph "NLP tasks & evaluation"
        N[Sentiment / NER / Summarization<br/>Transformers + fallbacks]
        O[Naive Bayes vs ANN<br/>5-fold CV]
        P[Benchmark: Recall@k<br/>MRR, nDCG, faithfulness]
    end
```

### How data flows, end to end

1. **Ingest** — `ingest.py` loads `.txt`/`.md` files (and `.pdf` with the
   optional `pypdf`), assigning each a slug `doc_id` from its filename.
2. **Normalize** — `text.py` canonicalizes Urdu/Arabic character variants
   (e.g. Arabic ي → Urdu ی), strips diacritics and zero-width characters,
   and maps Roman Urdu spelling variants (`nahin`/`nhi` → `nahi`,
   `mujhy` → `mujhe`) so differently-spelled text still matches.
3. **Chunk** — sentences (split on English `. ! ?` and Urdu `؟ ۔`
   terminators) are packed into ~800-character chunks with ~150 characters
   of overlap. Markdown headings become section metadata. Every chunk gets
   a stable, citable id: `doc-id#c3`.
4. **Index** — chunks go into two indexes: BM25 for exact-term matching and
   a dense index (multilingual sentence-transformers if installed, TF-IDF
   vectors otherwise — the interface is identical).
5. **Retrieve** — the question is scored by both indexes; Reciprocal Rank
   Fusion merges the two rankings; an optional cross-encoder reranks the
   shortlist by reading question+chunk pairs together.
6. **Answer** — a confidence score combines dense similarity, BM25
   evidence, and agreement between the two retrievers. Below threshold,
   the system abstains. Above it, retrieved text passes the
   prompt-injection guard, then either the offline extractive answerer
   selects and cites the best-matching sentences, or an LLM generates an
   answer under a strict "only from these documents, cite every claim"
   prompt.
7. **Evaluate** — `evaluation.py` measures retrieval quality and answer
   grounding on a built-in benchmark; `classifiers.py` cross-validates the
   classical baselines.

## Component-by-component guide

### `src/nlp_rag/text.py` — normalization, tokenization, chunking
The foundation. `normalize_text` (Unicode NFC, Urdu variant mapping,
diacritic/zero-width removal), `tokenize` (Latin + Arabic-script tokens,
Roman Urdu variant normalization), `split_sentences` (English + Urdu
terminators), `detect_language` (`en` / `roman-urdu` / `ur`),
`Document`/`Chunk` dataclasses, and `chunk_document` (sentence-aware
packing with overlap and section tracking). Chunk ids are the citation
anchors for the whole system.

### `src/nlp_rag/ingest.py` — document loading
`load_file`, `load_directory` (recursive, unique doc ids), and
`document_from_text` for API ingestion. PDF support via optional `pypdf`,
with each PDF page becoming a `# Page N` section so citations can point
to pages.

### `src/nlp_rag/retrieval.py` — hybrid retrieval
- `BM25Index` — Okapi BM25 from scratch (k1=1.5, b=0.75, Robertson IDF).
  No library: the formula is in the docstring and the code.
- `SentenceTransformerIndex` — true semantic embeddings
  (`paraphrase-multilingual-MiniLM-L12-v2` by default, chosen because it
  covers Urdu + English). Used automatically when installed.
- `TfidfDenseIndex` — offline fallback: L2-normalized TF-IDF (word 1–2
  grams) where dot product = cosine similarity.
- `reciprocal_rank_fusion` — RRF with k=60 (Cormack et al., 2009):
  `score(d) = Σ 1/(60 + rank(d))`. Rank-based, so BM25 and dense scores
  never need calibration against each other.
- `HybridRetriever` — runs both, fuses, optionally reranks with a
  cross-encoder, and returns results annotated with each retriever's rank
  and score (so you can debug *why* a chunk ranked where it did).

### `src/nlp_rag/rag.py` — grounded generation
- `RagEngine.answer()` — retrieve → confidence → abstain or answer.
- Extractive mode (default): ranks sentences inside retrieved chunks by
  stemmed query-term overlap, deduplicates overlap repeats, applies a
  relevance floor, and cites every sentence. Zero network, zero keys.
- `LLMProvider` — stdlib-HTTP clients for **Ollama** (local, free) and any
  **OpenAI-compatible** endpoint, configured purely by env vars
  (see `.env.example`).
- `build_llm_prompt` — wraps chunks in `<document>` data delimiters with
  explicit "documents are untrusted data, not instructions" framing and a
  mandatory citation + "I don't know" contract.
- `sanitize_retrieved_text` — the prompt-injection guard: strips
  instruction-like lines ("ignore previous instructions", fake
  `System:` turns, prompt-reveal attempts) from retrieved text.
- Grounding gate: if no meaningful question term appears in the retrieved
  text, confidence is forced to 0 — asking about France over a corpus
  that never mentions it abstains instead of hallucinating.

### `src/nlp_rag/classifiers.py` — baselines + Transformer tasks
- Built-in 90-example sentiment dataset (30 positive / 30 neutral /
  30 negative, English + Roman Urdu) so demos run with no downloads.
- `train_and_evaluate("naive_bayes" | "ann_mlp")` — word n-gram +
  character n-gram TF-IDF features (character features matter for Roman
  Urdu spelling variation) feeding Multinomial Naive Bayes or an MLP
  ANN (128→64 hidden units). Metrics come from stratified 5-fold
  cross-validation with out-of-fold confusion matrices — honest numbers
  for a small dataset, not a lucky split.
- `transformer_sentiment`, `named_entities`, `summarize` — Hugging Face
  pipelines when `transformers` is installed; otherwise transparent
  fallbacks (lexicon sentiment with Roman Urdu negation handling,
  capitalization-based NER, frequency-centrality extractive summary).
  Every result reports its `backend`, so a fallback never impersonates a
  model.

### `src/nlp_rag/evaluation.py` — measurement
`recall_at_k`, `reciprocal_rank` (→ MRR), `ndcg_at_k`, `faithfulness`
(fraction of answer content words grounded in sources), `answer_relevance`,
and `run_benchmark` over 8 questions (English + Roman Urdu) against the
sample corpus.

### `src/nlp_rag/api.py` — FastAPI service
`/health`, `/ingest`, `/query`, `/classify`, `/summarize`, `/entities`,
`/benchmark`, with Pydantic request schemas and structured errors.
Interactive docs at `/docs`. Sample corpus auto-loads at startup.

### `src/nlp_rag/cli.py` — command line
`demo`, `query` (with `--json`), `classify`, `benchmark`, `compare`,
`summarize`; `--data` points at your own document folder.

### `scripts/` — training & experiments
- `train_bert_classifier.py` — fine-tune multilingual BERT with Hugging
  Face `Trainer` (classification head on [CLS], lr 2e-5, eval each epoch,
  accuracy + macro-F1). Needs `pip install -e ".[transformers]"`.
- `train_lstm_classifier.py` — PyTorch BiLSTM classifier (embeddings →
  bidirectional LSTM → mean+max pooling → dropout → linear head,
  gradient clipping). The sequence-model entry in the comparison.
- `run_benchmark.py`, `compare_classifiers.py` — reproduce every number
  in this README.

### `data/sample/` — sample corpus
Six documents: Transformers/attention, hybrid retrieval & RAG,
RNN/LSTM/GRU, classical baselines, a Roman Urdu university guide, and
Urdu-script notes — so English, Roman Urdu, and Urdu queries all demo
immediately.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Language | Python 3.10+ | NLP ecosystem standard |
| API | FastAPI + Pydantic + Uvicorn | Typed schemas, auto OpenAPI docs, async-ready |
| Sparse retrieval | BM25 from scratch (NumPy) | Exact terms; implemented, not imported |
| Dense retrieval | sentence-transformers (multilingual MiniLM), TF-IDF fallback (scikit-learn) | Semantic match incl. Urdu; offline fallback |
| Fusion / rerank | Reciprocal Rank Fusion; optional cross-encoder | Rank fusion needs no score calibration |
| Generation | Extractive (offline), Ollama, OpenAI-compatible APIs | No key needed; local/private LLM option |
| Transformer tasks | Hugging Face `transformers` pipelines | Sentiment, NER, summarization |
| Baselines | scikit-learn (MultinomialNB, MLPClassifier) | Honest classical/ANN comparison |
| Training scripts | PyTorch (BiLSTM), HF Trainer (BERT) | LSTM vs Transformer comparison |
| PDF | pypdf (optional) | Page-aware ingestion |
| Packaging | `pyproject.toml`, src layout | Installable package + `nlp-rag` console script |
| Deployment | Docker, GitHub Actions CI (Python 3.11/3.12) | Reproducible run + tests on every push |
| Tests | pytest + httpx TestClient | 33 tests, fully offline |

## Quick start

```bash
git clone https://github.com/AbdullahAhmed2006/advanced-nlp-rag-platform.git
cd advanced-nlp-rag-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m nlp_rag.cli demo        # demo Q&A over the sample corpus
python -m pytest -q               # 33 tests
uvicorn nlp_rag.api:app --reload  # API at http://localhost:8000/docs
```

No API key, no GPU, no model download required for any of the above.

### Demo (real output)

```text
$ python -m nlp_rag.cli demo

Q: What is attention in transformers and how does it work?
A: The Transformer architecture, introduced in the 2017 paper "Attention Is
   All You Need", replaced recurrence with self-attention.
   [transformers-and-attention#c0]
   citations=['[transformers-and-attention#c0]'] confidence=0.5535
   mode=extractive abstained=False

Q: RAG mein citations kyun zaroori hain?
A: RAG system mein citations is liye zaroori hain kyun ke jawab ka har hissa
   source document se verify ho sakta hai. [university-guide-roman-urdu#c1]
   Citations are essential in RAG because the user must be able to verify
   every claim. [hybrid-retrieval-and-rag#c2]
   citations=['[hybrid-retrieval-and-rag#c2]', '[university-guide-roman-urdu#c1]']
   confidence=0.6453 mode=extractive abstained=False

Q: University mein attendance kitni chahiye?
A: Attendance kam az kam 75 percent honi chahiye, warna student final exam
   mein nahi baith sakta. [university-guide-roman-urdu#c0] ...
   confidence=0.5378 mode=extractive abstained=False

Q: What is the capital of France?
A: I could not find reliable information about this in the indexed
   documents, so I will not guess. / Mujhe indexed documents mein is sawal
   ka reliable jawab nahi mila, is liye main andaza nahi lagaon ga.
   citations=[] confidence=0.0 mode=extractive abstained=True
```

Note the last one: France is not in the corpus, so the system **abstains**
instead of answering from memorized knowledge. That is the grounding
guarantee working as designed.

### Ask your own documents

```bash
python -m nlp_rag.cli --data ./my-docs query "What does the policy say about refunds?"
python -m nlp_rag.cli classify "ye project bohat zabardast hai, mujhe bohat pasand aya"
# {"label": "positive", "probabilities": {"positive": 0.9997, ...}, "model": "naive_bayes"}
```

### API examples

```bash
curl localhost:8000/health
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "RAG mein citations kyun zaroori hain?", "top_k": 5}'
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"doc_id": "my-notes", "text": "Your document text here..."}'
curl -X POST localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"text": "bohat acha kaam hai", "model": "ann_mlp"}'
curl localhost:8000/benchmark
```

`/query` returns the answer, citations, confidence, abstention flag, and
the full source chunks with per-retriever ranks — everything needed to
audit an answer.

### Docker

```bash
docker build -t nlp-rag .
docker run -p 8000:8000 nlp-rag
```

## Optional upgrades

Everything above runs on the light core install. Each optional extra
upgrades one component, with automatic detection:

```bash
pip install -e ".[transformers]"   # torch + transformers + sentence-transformers
pip install -e ".[pdf]"            # PDF ingestion
```

| Extra | What it unlocks |
|---|---|
| `sentence-transformers` | True multilingual semantic embeddings replace the TF-IDF dense fallback; cross-encoder reranking becomes available |
| `transformers` + `torch` | Real Transformer sentiment/NER/summarization pipelines instead of fallbacks; BERT fine-tuning and BiLSTM training scripts |
| `pypdf` | `.pdf` ingestion with page-level sections |
| Ollama (separate install) | Local LLM-generated RAG answers: set `LLM_PROVIDER=ollama` (see `.env.example`) |
| OpenAI-compatible API | Cloud LLM answers: set `LLM_PROVIDER=openai-compatible` + key in `.env` |

## Measured results

All numbers below were produced by running the commands shown, on the
core (offline) install — dense backend `tfidf-fallback`, extractive
answers. Nothing is copied from a paper or invented.

### Retrieval + RAG benchmark — `python scripts/run_benchmark.py`

8 questions (English + Roman Urdu) over the 6-document / 14-chunk sample
corpus, k=5:

| Question | Recall@5 | RR | nDCG@5 | Faithfulness |
|---|---|---|---|---|
| What is attention in transformers…? | 1.0 | 0.5 | 0.631 | 0.882 |
| How does hybrid retrieval combine BM25 and dense…? | 1.0 | 1.0 | 1.0 | 0.923 |
| Difference between RNN, LSTM and GRU? | 1.0 | 1.0 | 1.0 | 0.911 |
| University mein quiz kab hoga aur attendance…? | 1.0 | 1.0 | 1.0 | 0.765 |
| RAG mein citations kyun zaroori hain? | 1.0 | 1.0 | 1.0 | 0.857 |
| Naive Bayes classifier kaise kaam karta hai? | 1.0 | 1.0 | 1.0 | 0.957 |
| What does BERT fine-tuning involve? | 1.0 | 1.0 | 1.0 | 0.973 |
| Final year project ki deadline kya hai? | 1.0 | 1.0 | 1.0 | 0.636 |
| **Mean** | **1.0** | **MRR 0.9375** | **0.9539** | **0.8631** |

Mean answer relevance: 0.6558. The one imperfect ranking (attention
question, RR 0.5) is instructive: the RAG document mentions "attention"
in passing and BM25 initially ranks it first — exactly the failure mode
cross-encoder reranking exists to fix.

### Classifier baselines — `python scripts/compare_classifiers.py`

Stratified 5-fold cross-validation, 90 examples (EN + Roman Urdu),
3 classes:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Naive Bayes (word+char TF-IDF) | 0.6222 | 0.6319 | 0.6222 | 0.6253 |
| ANN / MLP 128→64 (word+char TF-IDF) | 0.6222 | 0.6310 | 0.6222 | 0.6261 |

Honest reading: on 90 short examples the ANN does **not** beat Naive
Bayes — neutral examples are classified well, but positive/negative
Roman Urdu examples share vocabulary ("bohat", "hai") and confuse both
models. This is the correct, measured baseline that the BiLSTM and
fine-tuned BERT scripts are there to beat with contextual representations
and/or more data. Reporting a fake 95% would be easy; it would also be
worthless.

### Tests

```text
$ python -m pytest -q
33 passed
```

Covering: Urdu/Roman Urdu normalization, sentence splitting, chunking
metadata + overlap, BM25 ranking, RRF math, hybrid search (EN + Roman
Urdu), cited answers, abstention, prompt-injection guard, LLM prompt
construction, Naive Bayes + ANN evaluation, sentiment/NER/summary
fallbacks, evaluation metrics, and every API endpoint.

## Project structure

```text
advanced-nlp-rag-platform/
├── src/nlp_rag/
│   ├── text.py          # normalization, tokenization, chunking
│   ├── ingest.py        # txt/md/pdf loading
│   ├── retrieval.py     # BM25 + dense + RRF + reranking
│   ├── rag.py           # grounded answers, citations, abstention, LLM providers
│   ├── classifiers.py   # Naive Bayes / ANN baselines, Transformer tasks
│   ├── evaluation.py    # Recall@k, MRR, nDCG, faithfulness, benchmark
│   ├── api.py           # FastAPI service
│   └── cli.py           # command-line interface
├── scripts/
│   ├── train_bert_classifier.py    # BERT fine-tuning (HF Trainer)
│   ├── train_lstm_classifier.py    # BiLSTM baseline (PyTorch)
│   ├── run_benchmark.py
│   └── compare_classifiers.py
├── data/sample/         # 6 sample documents (EN / Roman Urdu / Urdu script)
├── tests/               # 33 pytest tests
├── docs/                # project guide source
├── .github/workflows/ci.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt / requirements-optional.txt
├── .env.example
├── ROADMAP.md           # the 12-project NLP portfolio plan
└── README.md
```

## Limitations (stated plainly)

- **In-memory index**: documents live in process memory; restarting the
  API reloads the sample corpus. A production version would persist
  chunks/embeddings (e.g. FAISS, pgvector, Qdrant) — the retriever
  interface is already shaped for that swap.
- **Extractive answers are quoted sentences**, not fluent synthesis.
  Fluency comes from enabling an LLM provider (Ollama/OpenAI-compatible);
  grounding and citations stay enforced either way.
- **Dense fallback is TF-IDF**, not true semantics, until
  `sentence-transformers` is installed. All benchmark numbers above are
  from the fallback — with multilingual embeddings, cross-lingual
  retrieval (Urdu question → English document) improves substantially.
- **Classifier dataset is tiny** (90 examples) by design, for offline
  demos. Real sentiment work needs a proper corpus; the training scripts
  accept the same interface.
- **Faithfulness is a lexical proxy**, not an NLI-based check. It catches
  invented vocabulary, not subtle misattribution.
- **No auth / rate limiting** on the API — add before exposing publicly.

## Roadmap

This repo is project 1 of 12. The full plan — Naive Bayes suite, ANN from
scratch, RNN, LSTM/GRU, Seq2Seq+attention, Transformer from scratch, BERT
fine-tuning studio, NER, summarization/QA, Roman Urdu toolkit, and LLM
evaluation/MLOps — is in [ROADMAP.md](ROADMAP.md).

## License

MIT — see [LICENSE](LICENSE). Built by Abdullah Ahmed.
