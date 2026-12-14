# Agentic RAG — simple version (LangChain + LangGraph + Groq + Gemini + Qdrant)

One file to learn from: **`main.py`** — read it top to bottom (or run **`notebooks/agentic_rag.ipynb`**, which contains the same code cell by cell).

## How the agent thinks

Plain RAG = always search documents → answer. **Agentic** RAG adds a brain
that decides and checks its own work:

```
0. decide     "Hi!" / maths / chat ──→ answer directly (NO search — fast)
      │                                  ("What is LangGraph?" needs docs ↓)
1. retrieve   HYBRID search: Qdrant vector + BM25 keyword, merged
      ↓
2. grade      LLM checks: "are these chunks really relevant?"
      ↓
   ├─ relevant ───────────────→ 4. generate (answer with sources)
   └─ nothing relevant ─→ 3. rewrite the question → back to 1 (max 2 times)
```

Skipping search when it isn't needed is a feature, not a shortcut: it's
faster/cheaper, and random documents can't pollute a simple chat answer.

## Setup & Run

### 1. Install dependencies & configure `.env`

```powershell
uv sync
Copy-Item .env.example .env
```

Set your API keys in `.env`:
- `GROQ_API_KEY` (from <https://console.groq.com/keys>)
- `GOOGLE_API_KEY` (from <https://aistudio.google.com/apikey>, used by `gemini-embedding-2-preview`)
- `QDRANT_URL=http://localhost:6333` (default for local Qdrant Docker; leave `QDRANT_API_KEY=` empty locally, or set both for Qdrant Cloud)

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
uv run python main.py "What is LangGraph?"     # ask one question
uv run python main.py                          # interactive mode
uv run jupyter lab                             # or open notebooks/agentic_rag.ipynb
```

## Your documents

Put `.txt`, `.md` or `.pdf` files in `data/sample_docs/` and run again —
sample files about LangChain / LangGraph / RAG are included so the demo
works immediately. Nothing else to change.

## Files

```
main.py                        ALL the code (settings, Gemini embeddings, loading,
                               Qdrant, the 4 agent steps, the graph, CLI)
notebooks/agentic_rag.ipynb    the full self-contained code, cell by cell
data/sample_docs/              your documents go here
.env.example                   copy to .env and configure API keys + QDRANT_URL
docker-compose.yml             local Qdrant Docker service
pyproject.toml                 dependencies (installed with uv)
```

## Good first experiments

1. Change `TOP_K`, `CHUNK_SIZE`, `MAX_REWRITES` at the top of `main.py` (or in `.env`).
2. Change `GROQ_MODEL` in `.env` (e.g. `llama-3.1-8b-instant` = faster).
3. Ask something the documents don't cover — watch steps 2–3 loop, then
   the agent honestly says it doesn't know instead of inventing an answer.
4. Replace your own PDFs in `data/sample_docs/`.

> Note on embeddings & vector DB: Embeddings use Google Gemini
> (`GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")`), and
> vectors are stored in Qdrant (`QdrantVectorStore`) running in Docker at
> `http://localhost:6333` by default (or Qdrant Cloud when `QDRANT_URL` and
> `QDRANT_API_KEY` are set in `.env`).
