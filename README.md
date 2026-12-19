# Code Navigator

**Paste any public GitHub project link and ask questions about it in plain English—with accurate, fast answers backed by the exact right files.**

---

## For Everyone (Non-Technical Overview)

### What Problem Does It Solve?
Understanding an unfamiliar software project usually takes hours of digging through dozens or hundreds of files. **Code Navigator** acts like a **smart librarian for code**: give it a link, ask a question in normal English, and it finds the right parts of the project and explains them clearly.

### How It Works in 3 Steps
1. **Add a Project** — Paste a public GitHub link and click **Add Project**. Code Navigator reads the code neatly—keeping whole functions and classes together instead of chopping pages in half.
2. **Keep It Updated (Fast)** — When the project changes, click **Check for Updates**. It checks a digital "fingerprint" of every file and updates **only what actually changed**, instead of starting from scratch.
3. **Ask Questions** — Ask anything in plain English (like *"What does this project do?"* or *"Where does login happen?"*). Every answer lists the **Files used** so you can verify it yourself.

### Why It's Better Than a Basic Code Chatbot

| Feature | Plain-English Benefit | Technical Implementation |
| --- | --- | --- |
| **Smart Code Reading** | Reads complete functions and classes instead of broken half-snippets, and skips junk files | Tree-sitter AST chunking across 9 languages + lockfile filtering |
| **Fast Updates** | Re-syncing only updates what changed instead of redoing the whole project | SHA-256 file & chunk hashing persisted in SQLite (WAL mode) |
| **Built-In Report Card** | Automatically grades search accuracy so updates don't make answers worse | 30-query IR benchmark gated in GitHub Actions CI |
| **Safe & Reliable** | Only accepts valid public GitHub links, never runs downloaded code, and stays responsive | Strict URL validation, git hooks disabled, clone timeout, threadpool routes |

---

## For Engineers & Interviewers (Technical Deep Dive)

### Architecture

```mermaid
flowchart LR
    UI["React Workspace\n(Frontend/src/App.jsx)"] -->|POST /api/ingest & /api/reindex| API["FastAPI Backend\n(Backend/main.py)"]
    UI -->|GET /api/projects/:ns/stats| API
    UI -->|POST /api/query| API

    API -->|Validated HTTPS shallow clone\nhooks disabled + timeout| GIT["Git Clone"]
    GIT --> INC["IncrementalASTIndexer"]
    INC -->|SHA-256 file & chunk diff| SQL["SQLite State\n(data/index_state.db, WAL)"]
    INC -->|New/changed files only| AST["TreeSitterASTChunker\n(9 grammars + fallback)"]
    AST -->|Embed & upsert changed chunks| PC["Pinecone Vector Store"]
    INC -->|Delete stale vector IDs| PC

    API -->|Top-5 similarity + Gemini| PC
    CI["GitHub Actions CI"] -->|Offline benchmark gate| BENCH["30-Query Benchmark\n(Backend/benchmark/runner.py)"]
```

### Core Features

1. **Tree-sitter AST Chunking** (`Backend/Indexer/ast_chunker.py`)
   - Supports **9 grammars**: Python, JavaScript/JSX, TypeScript, TSX, C, C++, Go, Rust, and Java, with an overlapping line-window fallback for config/doc files (YAML, Dockerfile, Markdown, CSS, etc.).
   - Preserves decorators, leading comments, qualified symbol names (`Class.method`), unwraps React hooks (`useCallback`, `memo`, `forwardRef`), splits oversized symbols with line overlap, and captures uncovered `module_top_level` code.
   - Excludes ignored directories, binaries, and lockfiles (`package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, etc.).
2. **SHA-256 Incremental Indexing** (`Backend/Indexer/incremental_indexer.py`, `Backend/Indexer/db_runtime.py`)
   - Tracks `files` (`file_hash`) and `ast_chunks` (`vector_id`, `symbol_name`, `symbol_type`, `content_hash`, `start_line`, `end_line`) in SQLite with WAL mode, `foreign_keys = ON`, and `ON DELETE CASCADE`.
   - **Line-shift-invariant vector IDs**: IDs hash `(repo_id, file_path, symbol_type, symbol_name, content_hash, occurrence, part_index)`—excluding line numbers so adding blank lines above a function updates SQLite metadata without re-embedding.
   - **Safe mutation order**: Vector store deletes/upserts run *before* SQLite commits so failed writes never falsely mark a file as synced.
3. **Automated 30-Query Retrieval Benchmark** (`Backend/benchmark/`)
   - Evaluates `fixed_window` vs. `ast_tree_sitter` across 30 curated queries (`dataset_30.json`) covering the indexer, API, CLI, Streamlit prototype, React UI, and Docker config.
   - Measures `Hit@K`, `Recall@K`, `Precision@K`, `NDCG@K`, file/symbol `MRR`, query latency (`p50`/`p95`), and incremental sync speedups.
   - Excludes self-benchmark files and `README.md` to prevent data leakage.
   - Supports `--backend lexical` (offline TF-IDF for CI), `--backend huggingface` (`BAAI/bge-small-en-v1.5`), and `--backend pinecone` (live index), plus CI failure flags (`--fail-under-hit5`, `--fail-under-mrr`).

---

### Measured Benchmark Results (30 Queries, Offline `lexical_tfidf`)

> **Transparency note:** The numbers below come from the deterministic offline `lexical_tfidf` baseline used in GitHub Actions CI (zero API keys or model downloads). Semantic embedding evaluation with `BAAI/bge-small-en-v1.5` (`--backend huggingface`) and live Pinecone (`--backend pinecone`) are built into the same runner.

| Strategy | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR (File) | MRR (Symbol) | NDCG@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_window` | 97 | 0.6667 | 1.0000 | 1.0000 | 1.0000 | 0.8167 | 0.0000 | 0.8639 | 0.323 | 0.440 |
| `ast_tree_sitter` | 172 | **0.8000** | 1.0000 | 1.0000 | 1.0000 | **0.9000** | **0.7550** | **0.9262** | **0.309** | **0.416** |

#### Incremental SHA-256 Sync (28 files, 249 chunks, in-memory store)

| Scenario | Time (ms) | Unchanged Files | Chunks Embedded | Chunks Reused | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold full index | 102.98 | 0 | 249 | 0 | 1.00x |
| No-op re-sync | **18.11** | 28 | **0** | 249 | **5.69x** |
| Single-file edit | **25.42** | 27 | **1** | 249 | **4.05x** |

---

### Engineering & Security Highlights

- **Non-blocking FastAPI routes**: Blocking git clones, AST parsing, embedding generation, and Pinecone/SQLite calls use `def` routes so FastAPI runs them in its threadpool without stalling the event loop.
- **Clone & input hardening**: Enforces `https://github.com/<owner>/<repo>` (rejects non-HTTPS schemes, arbitrary hosts, credentials, ports, query strings, fragments, and `..`), uses `--depth 1 --single-branch --`, sets `core.hooksPath=/dev/null` and `GIT_TERMINAL_PROMPT=0`, and enforces a configurable timeout (`CLONE_TIMEOUT_SECONDS=120`).
- **Collision-free namespaces**: Unified `owner_repo` format across both `Backend/main.py` and `Backend/ingestion.py`.
- **Configurable CORS**: Controlled by `ALLOWED_ORIGINS` (defaults to local Vite and Docker origins).
- **Docker persistence & safety**: Mounts `./Backend/data:/app/data`, ignores `.env`/`data/` in `.dockerignore`, checks `GET /api/health`, and gates frontend startup on `service_healthy`.
- **Automated CI**: `.github/workflows/ci.yml` runs `py_compile`, 12 unit/integration tests, the 30-query benchmark gate (writing Markdown results to `$GITHUB_STEP_SUMMARY`), and the Frontend production build.

---

### Project Structure

```text
Code Navigator/
├── Backend/
│   ├── main.py                  # FastAPI server (ingest, reindex, stats, delete, query, stream)
│   ├── ingestion.py             # Standalone CLI ingestion script
│   ├── Indexer/
│   │   ├── db_runtime.py        # SQLite WAL schema & runtime connection helper
│   │   ├── ast_chunker.py       # Tree-sitter 9-language AST chunker + fallback
│   │   └── incremental_indexer.py # SHA-256 diff engine, safe git clone, vector adapters
│   ├── benchmark/
│   │   ├── dataset_30.json      # 30 verified queries with expected files & symbols
│   │   ├── metrics.py           # Hit@K, Recall@K, Precision@K, MRR, NDCG@K, latency stats
│   │   └── runner.py            # CLI & comparison runner (lexical / huggingface / pinecone)
│   ├── tests/
│   │   └── test_indexer_and_benchmark.py  # 12 offline unit & integration tests
│   ├── app.py / query.py        # Earlier Streamlit / CLI prototype (Groq + Pinecone)
│   ├── .env.example             # Documented environment variables
│   ├── requirements.txt
│   └── Dockerfile
├── Frontend/
│   ├── src/App.jsx              # Plain-English single-page workspace UI
│   ├── src/App.css / index.css  # Custom dark theme design system (no CDN)
│   ├── package.json             # React 19, lucide-react, Vite 6 (Node 18 & 22 compatible)
│   └── Dockerfile               # node:22-alpine build -> nginx:alpine
├── .github/workflows/ci.yml     # Automated tests, benchmark gate & frontend build
└── docker-compose.yaml          # Full-stack container orchestration
```

---

### Quick Start

#### 1. Configure API Keys
Copy the template and fill in your Pinecone and Gemini API keys:
```bash
cp Backend/.env.example Backend/.env
```
Required for live indexing & chat:
- `PINECONE_API_KEY`
- `GEMINI_API_KEY`

#### 2. Run Locally (Development)
**Terminal 1 — Backend** (from `Backend/`):
```bash
venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
**Terminal 2 — Frontend** (from `Frontend/`):
```bash
npm install
npm run dev
```
Open the URL shown by Vite (usually `http://localhost:5173`).

#### 3. Run with Docker Compose
```bash
docker compose up --build
```
- **App UI**: `http://localhost`
- **API Health**: `http://localhost:8000/api/health`
- **Interactive API Docs**: `http://localhost:8000/docs`

> *Note:* The first Docker backend build is large because `torch` installs from PyPI.

#### 4. Run Tests & Benchmark (No API Keys Required)
```bash
# 12 unit & integration tests (from project root)
Backend/venv/bin/python -m unittest discover -s Backend/tests -v

# 30-query benchmark + CI threshold gate (from Backend/)
cd Backend
venv/bin/python -m benchmark.runner --backend lexical --fail-under-hit5 0.90 --fail-under-mrr 0.80

# Save formatted reports to inspect individual queries (Q01-Q30)
venv/bin/python -m benchmark.runner --backend lexical \
  --output benchmark/report.json \
  --markdown-output benchmark/report.md

# Real semantic embeddings (downloads BAAI/bge-small-en-v1.5 on first run)
venv/bin/python -m benchmark.runner --backend huggingface

# Live Pinecone namespace
venv/bin/python -m benchmark.runner --backend pinecone --namespace owner_repo
```

---

### API Overview

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service liveness check |
| `GET` | `/api/projects` | List indexed Pinecone namespaces |
| `POST` | `/api/ingest` | Validate & clone repo, run AST + SHA-256 sync (`force_full` optional) |
| `POST` | `/api/reindex` | Incremental re-sync for an existing repository |
| `GET` | `/api/projects/{namespace}/stats` | File count, code section count, and symbol breakdown |
| `DELETE` | `/api/projects/{namespace}` | Remove Pinecone namespace and SQLite tracking state |
| `POST` | `/api/query` | Ask a question with conversation history and file citations |
| `POST` | `/api/query/stream` | Streaming (SSE) query endpoint |
