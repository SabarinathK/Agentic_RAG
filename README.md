# Agentic RAG — LangChain + LangGraph + Groq + Gemini + Qdrant + LangSmith

Learn from **`main.py`** (one file, top to bottom) or run **`notebooks/agentic_rag.ipynb`** (simplified, cell-by-cell standalone notebook with LangSmith tracing).

## Working Flow

Plain RAG always searches documents before answering. **Agentic RAG** first decides whether retrieval is needed, runs **Qdrant native hybrid search** (dense Gemini embeddings + sparse `Qdrant/bm25` fused via RRF), grades the retrieved chunks, and rewrites the query if nothing is relevant.

![Working Flow](docs/working_flow.png)

Skipping search when it isn't needed is a feature, not a shortcut: it's faster/cheaper, and unrelated chunks can't pollute a simple chat answer.

## Setup & Run

### 1. Install dependencies & configure `.env`

```powershell
uv sync
Copy-Item .env.example .env
```

Set your environment variables in `.env`:
- `GROQ_API_KEY` (from <https://console.groq.com/keys>)
- `GOOGLE_API_KEY` (from <https://aistudio.google.com/apikey>, used by `gemini-embedding-2-preview`)
- `QDRANT_URL=http://localhost:6333` (default for local Qdrant Docker; leave `QDRANT_API_KEY=` empty locally, or set both for Qdrant Cloud)
- `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=agentic-rag` (optional, for LangSmith trace observability in <https://smith.langchain.com/>)

### 2. Start Qdrant with Docker

Make sure Docker Desktop is running, then start Qdrant locally with Docker Compose:

```powershell
docker compose up -d
```

Useful Docker Compose commands:
- Open Qdrant Web Dashboard: <http://localhost:6333/dashboard>
- Stop Qdrant: `docker compose down`
- Check logs: `docker compose logs -f qdrant`

### 3. Run the Agent

```powershell
uv run python main.py "What is NovaPulse's remote work and PTO policy?"   # ask one question
uv run python main.py                                                    # interactive mode
uv run jupyter lab                                                       # or open notebooks/agentic_rag.ipynb
```

## Your documents

A 15-page sample company handbook PDF is included at
`data/sample_docs/company_handbook.pdf` and loaded directly by path using
`PyPDFLoader` (`PDF_PATH` in `main.py` and `notebooks/agentic_rag.ipynb`).
Point `PDF_PATH` to your own PDF to query your own documents.

## Files

```
main.py                                ALL the code (settings, Gemini embeddings, Qdrant hybrid,
                                       PyPDFLoader, the agent steps, LangGraph, CLI)
notebooks/agentic_rag.ipynb            Self-contained simplified notebook + LangSmith tracing
data/sample_docs/company_handbook.pdf  15-page sample company handbook PDF
docs/                                  Flowchart diagram images for README
docker-compose.yml                     Local Qdrant Docker service
.env.example                           Copy to .env and configure API keys + QDRANT_URL
pyproject.toml                         Dependencies (installed with uv)
```

## Good first experiments

1. Change `TOP_K`, `CHUNK_SIZE`, `MAX_REWRITES` at the top of `main.py` (or in `.env`).
2. Change `GROQ_MODEL` in `.env` (e.g. `llama-3.1-8b-instant` = faster).
3. Ask something the handbook doesn't cover (e.g. `"How do I bake a chocolate cake?"`) — watch `grade_documents` → `rewrite_question` loop, then the agent honestly says it doesn't know instead of inventing an answer.
4. Point `PDF_PATH` in `main.py` or `notebooks/agentic_rag.ipynb` to your own PDF.

> Note on embeddings & vector DB: Dense embeddings use Google Gemini
> (`GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")`), sparse
> BM25 vectors use FastEmbed (`FastEmbedSparse(model_name="Qdrant/bm25")`), and
> Qdrant (`RetrievalMode.HYBRID`) fuses both server-side via RRF. Runs against
> local Qdrant Docker at `http://localhost:6333` by default (or Qdrant Cloud
> when `QDRANT_URL` and `QDRANT_API_KEY` are set in `.env`).

## Moving This Code to Production

This repo is intentionally kept simple for learning (`force_recreate=True` on every run, synchronous calls, no auth/API server). To deploy it in production, split **offline ingestion** from **online serving** and add reliability, security, and latency controls:

![Production Architecture](docs/production_flow.png)

### Key Code Changes Needed for Production

| Area | Current Prototype | Production Change |
| :--- | :--- | :--- |
| **Indexing** | `QdrantVectorStore.from_documents(..., force_recreate=True)` runs on every startup | Separate ingest job with document hashing; query via `QdrantVectorStore.from_existing_collection(...)` |
| **API & Streaming** | Synchronous CLI (`main.py`) / notebook | Async FastAPI or LangGraph Server using `ainvoke` / `astream_events` (SSE) |
| **Memory** | Stateless per question (`State` resets each call) | Add persistent LangGraph checkpointer (`PostgresSaver`) + `thread_id` |
| **Retrieval Quality** | `TOP_K = 4` directly from Qdrant | Retrieve `k=20` with Qdrant Hybrid RRF, then rerank down to top `4` |
| **Latency** | Sequential `for doc in state["documents"]` grading | Run `grade_documents` concurrently with `llm.abatch(...)` + Redis cache |
| **Resilience** | Single Groq provider, no retries | Add retries/timeouts and fallback LLM (e.g., Groq → Gemini) |
| **Security & Multi-Tenancy** | No auth, no tenant isolation, `.env` keys | Secret manager, input/output guardrails, and Qdrant payload metadata filters (`tenant_id` / ACLs) |
| **Observability** | Manual trace checks in LangSmith | Automated LangSmith evaluation datasets, alerts on error rate, token cost, and p95 latency |

