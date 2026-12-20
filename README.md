# Company Knowledge Base Assistant

A learning project for building a document question-answering system with retrieval-augmented generation (RAG). The project starts with the Google GenAI SDK, then evolves through LangChain, LangGraph, and LangSmith in separate phases.

## Architecture

The system has two pipelines. Ingestion runs when documents are added or updated; query processing runs for each user question.

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion pipeline (offline)"]
        F[Company documents] --> X[Text extraction]
        X --> C[Chunking]
        C --> E[Local embedding model]
        E --> S[(PostgreSQL + pgvector)]
        C --> S
    end

    subgraph Query["Question pipeline (online)"]
        Q[User question] --> QE[Embed question]
        QE --> R[Vector retrieval]
        S --> R
        R --> T[Retrieved text chunks + sources]
        T --> P[Prompt with question]
        Q --> P
        P --> L[Gemini LLM]
        L --> A[Answer with citations]
    end
```

Embeddings are used to find relevant text by meaning. The LLM receives the original retrieved text and the question, not the embeddings. PostgreSQL stores the text, its metadata, and its vector so that retrieval results can be traced back to their source.

## Learning phases

1. **Phase 0 - Bootstrap:** configuration, health endpoint, synthetic documents, and project setup.
2. **Phase 1 - Raw SDK RAG:** ingestion, chunking, local embeddings, pgvector retrieval, Gemini answers, and tests.
3. **Phase 2 - LangChain:** the same pipelines rebuilt on LangChain abstractions (embeddings, splitter, `PGVector`, prompt, chat model).
4. **Phase 3 - LangGraph:** query flow as a graph (`retrieve` → `refuse` or `generate`) with shared state.
5. **Phase 4 - LangSmith:** tracing and evaluation.

Each phase is designed to have its own commit so the implementation history shows how the system evolves.

## Phase 0 setup

Requirements: Python 3.12 or newer. Use `python3.12` explicitly if your default `python3` points to an older version.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python -m scripts.generate_docs
uvicorn app.main:app --reload
```

Check `http://127.0.0.1:8000/health`. It should return `{"status":"ok"}`.

The generated documents are synthetic examples for development, not real company policies. They are written under `data/` and are intentionally excluded from Git.

## Ingestion and query (LangChain)

Retrieval uses pgvector, embeddings run locally with the `all-MiniLM-L6-v2` model (384 dimensions, ONNX runtime via `fastembed`, so no PyTorch and no API quota), and answers come from Gemini through LangChain.

### One-time database setup

```bash
createdb -h /tmp -p 5432 rag_kb
createdb -h /tmp -p 5432 rag_kb_test
psql -h /tmp -p 5432 -d rag_kb -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -h /tmp -p 5432 -d rag_kb_test -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### Ingest the documents

Documents are split with `RecursiveCharacterTextSplitter`, embedded locally, and stored by LangChain's `PGVector`. The store keeps this project's vectors under the `COLLECTION_NAME` collection inside its own `langchain_pg_collection` and `langchain_pg_embedding` tables.

```bash
python -m app.ingest
```

### Ask a question

```bash
uvicorn app.main:app --reload
curl -s http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many annual leave days do employees get?"}'
```

The response contains the generated answer and the source chunks it used. This endpoint requires `GEMINI_API_KEY` in `.env`.

### Tests

```bash
python -m pytest
```

The retrieval tests run against the `rag_kb_test` database and are skipped automatically when it is unavailable.

## PostgreSQL options

The API connects to PostgreSQL with pgvector. The default `DATABASE_URL` in `.env.example` uses the local Homebrew PostgreSQL socket at `/tmp` on port `5432`.

An optional Compose service is included for a reproducible containerized database. It uses host port `5433` to avoid colliding with a local PostgreSQL server. If using Compose, set `DATABASE_URL` in `.env` to:

```text
postgresql+psycopg://rag_user:local_dev_only@localhost:5433/rag_kb
```

The Compose password is for local development only. Do not use it in a deployed environment.
