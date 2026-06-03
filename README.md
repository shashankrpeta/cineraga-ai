# 🎬 CineRaga AI

**Agentic RAG-based Indian Movie Recommendation System using Semantic Search**

CineRaga AI is an AI-powered movie assistant for Telugu and Indian cinema. Instead of simple keyword search, it understands natural language — moods, contexts, partial memories — and recommends movies with clear explanations.

---

## 🎯 What Makes This Different

| Feature | Traditional Recommenders | CineRaga AI |
|---|---|---|
| Search method | Keyword matching | Semantic vector search |
| Query type | "Telugu thriller 2020" | "I want a movie like Goodachari but more emotional" |
| Partial memory | ❌ | ✅ "Sathyaraj acted as a cricket coach" → Jersey |
| Explanation | Genre/rating match | Why this movie matches YOUR query |
| User memory | ❌ | ✅ Remembers "I don't like horror" |
| Architecture | Simple filter | Full LangGraph agentic pipeline |

---

## 💬 Example Queries

```
"Sathyaraj acted as a cricket coach — what movie is that?"
→ Jersey (2019) — Sathyaraj plays Coach Murthy, a cricket mentor

"Suggest Telugu thriller like Goodachari but more emotional"
→ Kshanam, Evaru, HIT — with explanations

"I want a funny Telugu movie for friends tonight, no horror"
→ Jathi Ratnalu, DJ Tillu, MAD

"Indian movies like Drishyam with family suspense"
→ Drushyam, similar family-suspense titles

"I don't like horror"
→ Saved to memory — future recommendations exclude horror
```

---

## 🏗️ Architecture

```
User Query
    ↓
Streamlit Frontend (localhost:8501)
    ↓
FastAPI Backend (localhost:8000)
    ↓
LangGraph Agent Orchestrator
    ├── Intent Understanding Node    — extracts intent, actors, genres, moods
    ├── Memory Retrieval Node        — loads user preferences
    ├── Semantic Search Node         — vector search in ChromaDB/Qdrant
    ├── Cast Context Search Node     — actor+role DB search (partial memory)
    ├── Latest Movies Node           — latest releases from TMDB
    ├── Ranking Node                 — weighted scoring (semantic + metadata + user prefs)
    ├── RAG Node                     — enriches with full DB metadata
    └── Response Node                — LLM generates grounded explanation
    ↓
PostgreSQL (movies, cast, preferences, feedback)
ChromaDB / Qdrant (movie embeddings)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Pydantic |
| Agent | LangGraph |
| Vector DB | ChromaDB (local) / Qdrant (production) |
| Relational DB | SQLite (local) / PostgreSQL (production) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| LLM | Claude API / OpenAI / Gemini / No-key fallback |
| Data source | TMDB API + IMDb datasets + Manual enrichment |
| Deployment | Docker Compose |

---

## ⚡ Quick Start (Local — No Docker)

### 1. Clone and setup

```bash
git clone https://github.com/your-username/cineraga-ai.git
cd cineraga-ai
make setup          # Creates .env from .env.example
```

### 2. Edit `.env`

Open `.env` and set at minimum:

```bash
# Required for data ingestion:
TMDB_API_KEY=your_tmdb_key_here       # Free at https://developer.themoviedb.org

# Required for AI explanations (choose one):
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_anthropic_key

# Or use no-key mode (returns results without LLM explanation):
LLM_PROVIDER=none
```

### 3. Install dependencies

```bash
make install
```

### 4. Ingest movie data (requires TMDB API key)

```bash
# Quick test: Telugu + Hindi movies from 2020-2026 (5 pages each, ~100 movies)
make ingest-tmdb-quick

# Full ingestion: all Indian languages (takes 30-60 minutes)
make ingest-tmdb
```

### 5. Build search documents and embeddings

```bash
make build-docs       # Creates rich text documents for every movie
make seed-context     # Load manual actor/role context (enables partial memory search)
make embed            # Generate embeddings and index to ChromaDB
```

### 6. Start the system

```bash
# Terminal 1 — Backend
make run-backend

# Terminal 2 — Frontend
make run-frontend

# Open in browser:
# Frontend: http://localhost:8501
# API docs: http://localhost:8000/docs
```

---

## 🐳 Docker Start (Production-like)

```bash
make setup           # Create .env
# Edit .env with your API keys
make docker-up       # Starts postgres + qdrant + backend + frontend

# Run data pipeline inside the container:
docker exec cineraga_backend python scripts/ingest_tmdb.py --languages te hi --start-year 2015 --end-year 2026
docker exec cineraga_backend python scripts/build_search_documents.py
docker exec cineraga_backend python scripts/seed_manual_context.py
docker exec cineraga_backend python scripts/generate_embeddings.py
```

---

## 📁 Project Structure

```
cineraga-ai/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app entry point
│   │   ├── config.py                  # All settings from .env
│   │   ├── agents/
│   │   │   ├── graph.py               # LangGraph agent + state
│   │   │   ├── intent_node.py         # Query → intent + entities
│   │   │   ├── retrieval_node.py      # Semantic + cast + memory retrieval
│   │   │   ├── ranking_node.py        # Multi-signal ranking
│   │   │   └── rag_node.py            # DB enrichment + LLM response
│   │   ├── services/
│   │   │   ├── embedding_service.py   # sentence-transformers / OpenAI
│   │   │   ├── vector_service.py      # ChromaDB / Qdrant abstraction
│   │   │   ├── llm_service.py         # Anthropic / OpenAI / Gemini / none
│   │   │   └── ranking_service.py     # Weighted scoring formula
│   │   ├── db/
│   │   │   ├── models.py              # All SQLAlchemy tables
│   │   │   ├── database.py            # Engine + session + init
│   │   │   └── crud.py                # All DB read/write operations
│   │   └── api/
│   │       ├── routes_recommend.py    # POST /recommend, /memory-search
│   │       ├── routes_movies.py       # GET /movies/search, /movies/{id}
│   │       └── routes_feedback.py     # POST /feedback, /memory/preferences
│   └── scripts/
│       ├── ingest_tmdb.py             # Fetch movies from TMDB
│       ├── build_search_documents.py  # Create text docs for embedding
│       ├── generate_embeddings.py     # Batch embed + index to vector DB
│       └── seed_manual_context.py     # Load actor/role context CSV
├── frontend/
│   └── streamlit_app.py               # Full Streamlit UI
├── data/
│   └── manual/
│       └── actor_role_context.csv     # Partial memory enrichment data
├── docker-compose.yml
├── .env.example
├── Makefile
└── README.md
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `TMDB_API_KEY` | For ingestion | Get free at developer.themoviedb.org |
| `LLM_PROVIDER` | No (default: none) | `anthropic` \| `openai` \| `gemini` \| `none` |
| `ANTHROPIC_API_KEY` | If using Anthropic | Your Anthropic API key |
| `DATABASE_URL` | No (default: SQLite) | PostgreSQL URL for production |
| `VECTOR_DB_PROVIDER` | No (default: chroma) | `chroma` or `qdrant` |

---

## 🧪 API Examples

```bash
# Health check
curl http://localhost:8000/health

# Recommendation
curl -X POST http://localhost:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test123", "query": "Telugu thriller like Goodachari"}'

# Partial memory search
curl -X POST http://localhost:8000/api/memory-search \
  -H "Content-Type: application/json" \
  -d '{"query": "Sathyaraj cricket coach movie"}'

# Interactive API docs
open http://localhost:8000/docs
```

---

## 🗂️ Demo Queries

See `docs/demo_queries.md` for the full list of test queries with expected results.

Key tests:
- `"Sathyaraj cricket coach movie"` → **Jersey**
- `"Nani failed cricketer son movie"` → **Jersey**
- `"Prakash Raj strict father Telugu movie"` → **Bommarillu**
- `"Telugu thriller like Goodachari but emotional"` → Kshanam, Evaru, HIT
- `"Funny Telugu movie for friends no horror"` → Jathi Ratnalu, DJ Tillu, MAD

---

## 🚀 Resume Description

> Built **CineRaga AI**, an Agentic RAG-based Indian movie recommendation system using LangGraph, FastAPI, ChromaDB, and sentence-transformers. The system understands natural language queries and partial memory clues (e.g., "Sathyaraj as cricket coach" → Jersey) through a multi-agent pipeline combining semantic vector search, actor-character-context retrieval, user memory, and LLM-generated explanations grounded in retrieved Telugu and Indian movie data.

---

## 🔮 Future Improvements

- [ ] React frontend with richer UI
- [ ] Wikipedia/Wikidata plot enrichment
- [ ] IMDb non-commercial dataset integration  
- [ ] Voice search input
- [ ] Telugu language query support
- [ ] Group recommendation mode
- [ ] Sentiment analysis from reviews
- [ ] AWS deployment guide

---

## 📜 License

MIT License — see LICENSE file.
