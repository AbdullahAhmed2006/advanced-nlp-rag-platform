# NLP Portfolio Roadmap — 12 Projects

Goal: a complete, advanced NLP portfolio covering every major topic —
classical ML, neural sequence models, Transformers, LLMs and RAG — with a
multilingual thread (English + Roman Urdu + Urdu script) running through
it, because that is the gap most portfolios ignore.

| # | Project | Core topics | Status |
|---|---------|-------------|--------|
| 1 | **Advanced Multilingual NLP & Hybrid RAG Document Intelligence Platform** (this repo) | Hybrid BM25 + dense retrieval, RRF, cross-encoder reranking, grounded RAG with citations/abstention, prompt-injection guard, Transformer tasks, Naive Bayes/ANN baselines, BERT fine-tuning + LSTM scripts, evaluation (Recall@k/MRR/nDCG), FastAPI, Docker, CI | ✅ Done |
| 2 | Classical NLP Suite: Naive Bayes, Logistic Regression, SVM | TF-IDF, n-grams, Laplace smoothing, spam/sentiment/topic classification, precision/recall/F1, confusion matrices, error analysis | Planned |
| 3 | ANN Text Classifier from Scratch (NumPy) | Feed-forward neural network, backpropagation by hand, embeddings, dropout, Adam — no framework, pure math | Planned |
| 4 | RNN Language Model | Vanilla RNN, backpropagation through time, vanishing gradients, character/word-level generation | Planned |
| 5 | LSTM/GRU Sequence Lab | Bidirectional LSTM, GRU comparison, sequence classification + tagging, gradient clipping | Planned |
| 6 | Seq2Seq with Attention (Roman Urdu ↔ English Translation) | Encoder–decoder, Bahdanau/Luong attention, teacher forcing, BLEU evaluation | Planned |
| 7 | Transformer from Scratch (PyTorch) | Scaled dot-product attention, multi-head attention, positional encoding, layer norm, training loop | Planned |
| 8 | BERT Fine-Tuning Studio | Hugging Face Trainer, classification/NER/QA heads, hyperparameter sweeps, model cards | Planned |
| 9 | Named Entity Recognition + Information Extraction | Token classification (BIO tagging), CRF vs Transformer NER, relation extraction | Planned |
| 10 | Abstractive Summarization & Question Answering | T5/BART fine-tuning, ROUGE evaluation, extractive vs abstractive comparison | Planned |
| 11 | Multilingual & Roman Urdu NLP Toolkit | Roman Urdu normalization/transliteration, language identification, code-switching, Urdu-script processing | Planned |
| 12 | LLM Evaluation & MLOps for NLP | RAG evaluation (faithfulness/relevance), prompt engineering, model serving, monitoring, drift, CI/CD for ML | Planned |

## How the pieces connect

Projects 2–5 build the foundations (classical → ANN → RNN → LSTM).
Project 6 introduces attention, 7 rebuilds the Transformer by hand, and
8–10 apply pretrained Transformers to real tasks. Project 11 is the
multilingual differentiator, 12 is production engineering, and project 1
(this repo) is the flagship that already integrates the end state:
Transformers + LLM + RAG in one tested, deployable system.

Each project ships with: a README explaining the theory and the code,
measured evaluation results (never invented numbers), tests, and a demo
that runs offline where possible.
