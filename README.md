# Production RAG System (React + FastAPI + SQLAlchemy + Neon + Weaviate + LangGraph)

A production-ready Retrieval-Augmented Generation (RAG) monorepo featuring symmetric hybrid search, grounded inline citations, TTL cache management, LangChain/LangGraph orchestration, SQLAlchemy 2.0 async persistence on Neon PostgreSQL, and session-based authorization.

---

## 1. End-to-End Architecture & Workflows

```text
[React 19 SPA] --(REST / SSE / Cookies)--> [FastAPI Backend]
                                               |-- Auth & Sessions (PBKDF2 + HS256 JWT + Neon auth_sessions)
                                               |-- TTL Cache Manager (Embeddings + Tenant-invalidated Answers)
                                               |-- LangGraph + LangChain (check_cache -> retrieve -> generate)
                                               |-- Neon PostgreSQL via SQLAlchemy 2.0 (users, docs, chunks, chat)
                                               |-- Weaviate Cloud v4 (HNSW Cosine + BM25 Hybrid Search)
                                               +-- OpenAI-Compatible APIs (Symmetric Embeddings + Chat LLM)
```

### Core Workflows
1. **Authentication & Session Workflow (`/api/auth/*`)**:
   - Users register (`POST /api/auth/register`) or log in (`POST /api/auth/login`) with `PBKDF2-SHA256` hashed passwords.
   - Server issues an `HS256` JWT stored in both an `HttpOnly` cookie (`rag_session`) and Bearer response, backed by a revocable `auth_sessions` row in Neon.
   - Protected routes resolve `get_current_user` (enforced when `AUTH_REQUIRED=true`, or scoped to `default` tenant in local dev when `AUTH_REQUIRED=false`) and `logout` revokes the session token hash.
2. **Document Ingestion Workflow (`POST /api/documents/ingest`)**:
   - Computes a SHA-256 `content_hash` to deduplicate already-indexed documents.
   - Creates a `documents` row (`status="processing"`), splits text with recursive overlap (`chunker.py`), generates L2-normalized symmetric embeddings (`embeddings.py`), upserts vectors + metadata to Weaviate Cloud, records `document_chunks` in Neon, marks the document `indexed`, and invalidates the tenant's answer cache.
3. **Grounded RAG Query Workflow (`POST /api/chat` & `POST /api/chat/graph`)**:
   - **SSE Streaming (`POST /api/chat`)**: Ensures `chat_sessions`, saves the user prompt, embeds the query symmetrically (with TTL embedding cache), runs Weaviate hybrid search (`alpha = 0.7`, optional reranking), builds `[Source 1]` .. `[Source K]` grounded prompts, streams tokens via Server-Sent Events (`session`, `citations`, `token`, `done`), and persists the assistant reply + citations.
   - **LangGraph Workflow (`POST /api/chat/graph`)**: Executes a compiled `StateGraph` (`check_cache` → `retrieve` → `generate`) with `MemorySaver` checkpointing keyed by `session_id` and LangChain `ChatOpenAI` generation.

---

## 2. Repository Structure

```text
rag-system/
├── .env.example                                # Environment template (committed, no secrets)
├── .gitignore                                  # Ignores .env, .venv/, node_modules/, caches
├── README.md
│
├── infra/
│   ├── neon/migrations/001_init.sql            # Reference SQL DDL for Neon PostgreSQL
│   └── weaviate/setup_collection.py            # Idempotent Weaviate Cloud KnowledgeChunk setup
│
├── backend/
│   ├── requirements.txt                        # Pip dependencies for .venv
│   ├── pyproject.toml                          # Package metadata & pytest configuration
│   ├── app/
│   │   ├── main.py                             # FastAPI app, CORS, lifespan pools & services
│   │   ├── core/
│   │   │   ├── config.py                       # Typed Pydantic settings from .env
│   │   │   ├── logging.py                      # Structured logging with secret redaction
│   │   │   └── security.py                     # PBKDF2 hashing, JWT sessions, RBAC dependencies
│   │   ├── db/
│   │   │   ├── models.py                       # SQLAlchemy 2.0 ORM tables (users, auth_sessions, documents, chunks, chat)
│   │   │   ├── database.py                     # Async SQLAlchemy engine & metadata.create_all
│   │   │   ├── init_db.py                      # Standalone CLI to initialize SQL tables
│   │   │   ├── neon.py                         # Async repository backed by SQLAlchemy ORM
│   │   │   └── weaviate_client.py              # Weaviate Cloud v4 async hybrid search & upsert
│   │   ├── models/
│   │   │   └── schemas.py                      # Pydantic request/response/auth/citation schemas
│   │   ├── services/
│   │   │   ├── cache.py                        # TTLCache manager for embeddings & answers
│   │   │   ├── chunker.py                      # Recursive text chunker with overlap
│   │   │   ├── embeddings.py                   # Symmetric L2-normalized embedding client
│   │   │   ├── retriever.py                    # Weaviate hybrid search + optional reranker
│   │   │   ├── llm.py                          # Streaming chat LLM client with fallback
│   │   │   ├── ingestion.py                    # Deduplication -> chunk -> embed -> dual write
│   │   │   ├── rag_pipeline.py                 # SSE streaming RAG pipeline
│   │   │   └── rag_graph.py                    # LangGraph + LangChain RAG orchestrator
│   │   └── api/routes/
│   │       ├── auth.py                         # /api/auth/register, login, logout, me
│   │       ├── health.py                       # /api/health (Neon + Weaviate status)
│   │       ├── documents.py                    # /api/documents/ingest, list, delete
│   │       └── chat.py                         # /api/chat (SSE) & /api/chat/graph (LangGraph)
│   └── tests/
│       ├── test_chunker.py
│       ├── test_rag_pipeline.py
│       └── test_cache_and_security.py
│
└── frontend/
    ├── package.json                            # React 19, Vite, TypeScript, Tailwind CSS v4, Lucide
    ├── vite.config.ts
    ├── tsconfig.json
    ├── index.html
    ├── .env.example                            # VITE_API_BASE_URL=http://localhost:8000
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        ├── types/rag.ts                        # TypeScript interfaces
        ├── api/ragApi.ts                       # Typed REST & SSE stream client
        ├── hooks/useRagStream.ts               # Streaming chat state hook
        └── components/
            ├── HealthBadge.tsx                 # Live Neon & Weaviate status indicator
            ├── KnowledgeBase.tsx               # File upload / paste, ingest, status, delete
            └── ChatWindow.tsx                  # Streaming chat UI & expandable [Source N] cards
```

---

## 3. Step-by-Step Local Setup & Running Commands

### Step 1: Python `.venv` & Backend Dependencies
*(If Python 3.11+ is not installed on Windows: `winget install Python.Python.3.12` and restart your terminal.)*

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### Step 2: Configure Environment Files
```powershell
copy .env.example .env
copy frontend\.env.example frontend\.env
```
Update `.env` with your credentials:
- `NEON_DATABASE_URL`: Neon PostgreSQL connection string (`sslmode=require`)
- `WEAVIATE_URL` & `WEAVIATE_API_KEY`: Weaviate Cloud cluster URL and API key
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_FALLBACK_MODEL`: Chat completion provider
- `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`: Symmetric embedding provider
- `AUTH_SECRET_KEY`: Random 32+ character secret for signing session JWTs (`AUTH_REQUIRED=true` in production)

### Step 3: Initialize Database Tables (SQLAlchemy) & Weaviate Collection
SQLAlchemy automatically creates missing tables on FastAPI startup, or you can run the initializer directly:

```powershell
cd backend
python -m app.db.init_db
python ..\infra\weaviate\setup_collection.py
```

### Step 4: Run Backend & Tests
```powershell
cd backend
pytest
uvicorn app.main:app --reload --port 8000
```
API docs will be available at `http://localhost:8000/docs`.

### Step 5: Run Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
