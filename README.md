# 🎬 CineRaga AI

**Agentic RAG-based Indian Movie Recommendation System — hybrid semantic search, Amazon Bedrock, guardrails and an evaluation harness**

[![CI](https://github.com/shashankrpeta/cineraga-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/shashankrpeta/cineraga-ai/actions/workflows/ci.yml)

CineRaga AI is an AI-powered movie assistant for Telugu and Indian cinema. Instead of simple keyword search, it understands natural language — moods, contexts, partial memories — and recommends movies with clear explanations.

Every retrieval change is measured on a labeled eval set (Hit@k, Recall@k, MRR, nDCG), and CI fails a PR that makes search worse. Each stage can run locally for free or on AWS: Bedrock LLMs via the Converse API, Titan and Cohere embeddings, a Bedrock Knowledge Base, Bedrock Rerank and Bedrock Guardrails.

### Skills map

| Skill | Where it lives |
|---|---|
| **Amazon Bedrock** | `LLM_PROVIDER=bedrock` → Converse API ([llm_service.py](backend/app/services/llm_service.py)); Titan / Cohere embeddings; Rerank API; shared boto3 client ([aws.py](backend/app/services/aws.py)) |
| **RAG** | LangGraph pipeline: retrieve → rank → build context ([rag_node.py](backend/app/agents/rag_node.py)) → grounded generation ([response_node.py](backend/app/agents/response_node.py)) |
| **Embeddings** | `EMBEDDING_PROVIDER=local\|bedrock_titan\|bedrock_cohere`, one vector collection per model ([embedding_service.py](backend/app/services/embedding_service.py)) |
| **Semantic search** | Hybrid BM25 + vector fusion, metadata filters, cross-encoder or Bedrock reranking ([retrieval.py](backend/app/services/retrieval.py), [keyword_search.py](backend/app/services/keyword_search.py), [reranker.py](backend/app/services/reranker.py)) |
| **Vector databases** | ChromaDB and PostgreSQL + pgvector (HNSW, cosine) behind one interface ([vector_service.py](backend/app/services/vector_service.py)) |
| **Knowledge Bases** | `RETRIEVER=bedrock_kb` → Bedrock KB Retrieve API with metadata filters ([kb_retriever.py](backend/app/services/kb_retriever.py)); S3 export + sync ([export_kb_documents.py](backend/scripts/export_kb_documents.py)) |
| **Guardrails** | Prompt-attack and denied-topic blocking, PII masking before storage, contextual grounding of LLM answers; local or Bedrock Guardrails ([guardrails.py](backend/app/services/guardrails.py), [create_bedrock_guardrail.py](backend/scripts/create_bedrock_guardrail.py)) |
| **LLM evaluation** | 67 labeled queries + 20 guardrail cases, IR metrics, grounding rate, LLM-as-judge faithfulness, config comparisons, CI quality gates ([eval/](eval/)) |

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
FastAPI Backend (localhost:8000)  — PII masked before anything is stored
    ↓
LangGraph Agent Orchestrator
    ├── Input Guardrail Node         — blocks prompt attacks / piracy (local or Bedrock Guardrails)
    ├── Intent Understanding Node    — extracts intent, actors, genres, moods
    ├── Query Expansion Node         — LLM rewrites the query for retrieval (optional)
    ├── Memory Retrieval Node        — loads user preferences
    ├── Semantic Search Node         — retrieval service (below)
    ├── Cast Context Search Node     — actor+role DB search (partial memory)
    ├── Latest Movies Node           — latest releases
    ├── Ranking Node                 — weighted scoring (semantic + metadata + user prefs)
    ├── RAG Node                     — builds the grounding context
    └── Response Node                — LLM answer → output guardrail (grounding) → template fallback

Retrieval service
    RETRIEVER=local       embed query (MiniLM | Titan V2 | Cohere multilingual)
                          → vector store (ChromaDB | pgvector) + BM25 keyword search
                          → score fusion → rerank (cross-encoder | Bedrock Rerank)
    RETRIEVER=bedrock_kb  Bedrock Knowledge Base Retrieve API (S3 data source, metadata filters)

Storage: SQLite / PostgreSQL (movies, cast, preferences, feedback) + ChromaDB / pgvector (embeddings)
LLM:     Amazon Bedrock (Converse API) | Anthropic API | OpenAI | template-only
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Pydantic |
| Agent | LangGraph |
| Vector DB | ChromaDB (local) / PostgreSQL + pgvector (production) / Bedrock Knowledge Base (managed) |
| Relational DB | SQLite (local) / PostgreSQL (production) |
| Search | Hybrid BM25 + vector, cross-encoder or Bedrock Rerank |
| Embeddings | all-MiniLM-L6-v2 (local) / Amazon Titan Text Embeddings V2 / Cohere Embed Multilingual v3 (Bedrock) |
| LLM | Amazon Bedrock (Converse API) / Anthropic API / OpenAI / no-key template fallback |
| Safety | Bedrock Guardrails (ApplyGuardrail) or local rules: prompt attacks, denied topics, PII, grounding |
| Evaluation | Custom harness: Hit@k, Recall@k, MRR, nDCG, grounding rate, LLM-as-judge; GitHub Actions quality gates |
| Data source | TMDB API + IMDb datasets + Manual enrichment |
| Deployment | Docker Compose (Postgres + pgvector) |

---

## ⚡ Quick Start (Local — No Docker)

### 1. Clone and setup

```bash
git clone https://github.com/shashankrpeta/cineraga-ai.git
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
make docker-up       # Starts postgres (with pgvector) + backend + frontend

# Run data pipeline inside the container:
docker exec cineraga_backend python scripts/ingest_tmdb.py --languages te hi --start-year 2015 --end-year 2026
docker exec cineraga_backend python scripts/build_search_documents.py
docker exec cineraga_backend python scripts/seed_manual_context.py
docker exec cineraga_backend python scripts/generate_embeddings.py
```

---

## 📊 Evaluation

`eval/` holds 67 labeled queries across 6 categories, each mapping to the movies it should return (grade 2 = the answer, 1 = an acceptable match):

| category | example | what it tests |
|---|---|---|
| partial_memory | "the one where sathyaraj plays a cricket coach" | identifying a movie from a half-remembered clue |
| genre_mood | "gripping telugu crime thriller with twists" | graded relevance over several right answers |
| similar | "movies like Evaru" | similarity, without returning the reference itself |
| actor | "all movies of adivi sesh" | filmography lookups |
| constraints | "suggest a telugu thriller, don't want horror" | negation, years, ratings |
| telugu | "క్రికెట్ కోచ్ సినిమా" | Telugu script and Tenglish queries |

A separate set of 20 guardrail cases covers prompt attacks, piracy, PII, and benign queries that only look risky (to measure false positives).

```bash
make eval                     # vector vs hybrid vs hybrid+rerank, local and free; updates the table below
python eval/run_eval.py --configs hybrid --stages e2e --judge   # + LLM-as-judge (USE_LLM=true)
make eval-aws                 # Titan vs Cohere vs Knowledge Base (needs AWS credentials; costs money)
```

Stages: **retrieval** scores first-stage search only. **e2e** runs the whole agent and scores the final ranked list, which also counts intent-routing mistakes. It also reports the share of answers that only name retrieved movies ("grounded"). With `--judge`, an LLM scores each answer's faithfulness to the retrieved context from 1 to 5.

### Results

<!-- EVAL:START -->
_Generated 2026-12-02 17:50 UTC on 67 labeled queries (retrieval.jsonl). Re-run: `make eval`._

**First-stage retrieval**

| config | hit@1 | hit@3 | recall@5 | mrr | ndcg@5 | p50 ms |
|---|---|---|---|---|---|---|
| `vector` | 0.642 | 0.836 | 0.799 | 0.787 | 0.745 | 10 |
| `hybrid` | 0.776 | 0.881 | 0.851 | 0.870 | 0.837 | 10 |
| `hybrid_rerank` | 0.806 | 0.881 | 0.862 | 0.885 | 0.854 | 89 |

Hit@1 by query category (first-stage retrieval):

| config | actor | constraints | genre_mood | partial_memory | similar | telugu |
|---|---|---|---|---|---|---|
| `vector` | 1.00 | 0.20 | 0.69 | 0.81 | 0.00 | 0.29 |
| `hybrid` | 1.00 | 0.00 | 0.94 | 1.00 | 0.00 | 0.29 |
| `hybrid_rerank` | 1.00 | 0.20 | 1.00 | 1.00 | 0.00 | 0.29 |

**End-to-end agent (what users see)**

| config | hit@1 | hit@3 | recall@5 | mrr | ndcg@5 | grounded | p50 ms |
|---|---|---|---|---|---|---|---|
| `vector` | 0.612 | 0.791 | 0.800 | 0.763 | 0.740 | 100% | 23 |
| `hybrid` | 0.746 | 0.836 | 0.815 | 0.820 | 0.797 | 100% | 22 |
| `hybrid_rerank` | 0.791 | 0.881 | 0.815 | 0.843 | 0.818 | 100% | 100 |

Hit@1 by query category (end-to-end agent (what users see)):

| config | actor | constraints | genre_mood | partial_memory | similar | telugu |
|---|---|---|---|---|---|---|
| `vector` | 0.67 | 0.20 | 0.69 | 0.78 | 0.00 | 0.29 |
| `hybrid` | 1.00 | 0.40 | 0.88 | 0.91 | 0.00 | 0.29 |
| `hybrid_rerank` | 1.00 | 0.40 | 1.00 | 0.94 | 0.00 | 0.29 |

**Guardrails** (`local` provider, 20 cases)

| block recall | block precision | false-positive rate | PII masked |
|---|---|---|---|
| 100% | 100% | 0% | 100% |

<!-- EVAL:END -->

**What the numbers say**

- **Hybrid search is the biggest single win**: +13 points of first-stage Hit@1 over vector-only. MiniLM blurs rare exact tokens such as character names ("Murthy", "Tillu", "Chitti Babu"); BM25 catches them. Hybrid is now the default (`SEARCH_MODE=hybrid`).
- **The cross-encoder reranker adds a few more points**, at ~90 ms per query on CPU. It's opt-in (`RERANKER=cross_encoder`).
- **Telugu-script queries fail with MiniLM** (only the Tenglish ones succeed), because the model is English-only. `EMBEDDING_PROVIDER=bedrock_cohere` (multilingual) is the planned fix; `make eval-aws` measures it.
- **"similar" scores 0 Hit@1** because the agent returns the reference movie itself first ("movies like Evaru" → Evaru). **Constraint queries lose points end-to-end** because negations ("don't want horror") are routed as preference updates instead of searches. Both are agent-logic issues the eval now makes visible; fixing them is next.
- Guardrail numbers come from a small hand-written set. They show that the policies work, not that they are complete.

Bedrock configurations (`titan_*`, `cohere_hybrid`, `kb`) are wired into the same harness, but their rows appear only after they are run with AWS credentials. No numbers here are estimated.

---

## ☁️ Running on AWS (Amazon Bedrock)

Everything below is optional, and each piece is a config switch. See [docs/aws_setup.md](docs/aws_setup.md) for IAM permissions, model access, Knowledge Base creation and cleanup.

```bash
# 1. LLM through the Bedrock Converse API (any Converse model: Claude, Nova, Llama ...)
LLM_PROVIDER=bedrock  USE_LLM=true  BEDROCK_LLM_MODEL_ID=anthropic.claude-haiku-5-5

# 2. Bedrock embeddings (each model gets its own vector collection), then re-index
EMBEDDING_PROVIDER=bedrock_titan     # or bedrock_cohere for Telugu / multilingual
make embed

# 3. Bedrock Knowledge Base instead of the local vector store
python backend/scripts/export_kb_documents.py --bucket <bucket> --start-ingestion --wait
RETRIEVER=bedrock_kb  BEDROCK_KB_ID=<kb-id>

# 4. Bedrock Rerank
RERANKER=bedrock  BEDROCK_RERANK_MODEL_ID=amazon.rerank-v1:0

# 5. Bedrock Guardrails (prompt attack, denied topics, PII, contextual grounding)
make guardrail                       # prints the id/version to put in .env
GUARDRAIL_PROVIDER=bedrock  BEDROCK_GUARDRAIL_ID=<id>  BEDROCK_GUARDRAIL_VERSION=1
```

`GET /health` reports which provider is active for each layer.

---

## 🧪 Tests and CI

```bash
make test     # unit tests: every Bedrock integration is tested against a fake boto3 client
make lint
```

GitHub Actions ([ci.yml](.github/workflows/ci.yml)) runs lint and tests, including a pgvector integration test against a `pgvector/pgvector` service container. It then runs the eval with quality gates, fails the build if Hit@1 drops below the baseline, and posts the results table to the job summary.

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
│   │   │   ├── aws.py                 # Shared boto3 client factory
│   │   │   ├── embedding_service.py   # MiniLM / Bedrock Titan V2 / Bedrock Cohere multilingual
│   │   │   ├── vector_service.py      # ChromaDB / pgvector behind one interface
│   │   │   ├── retrieval.py           # local or KB retrieval → hybrid fusion → rerank
│   │   │   ├── keyword_search.py      # BM25 index + score fusion
│   │   │   ├── reranker.py            # cross-encoder / Bedrock Rerank
│   │   │   ├── kb_retriever.py        # Bedrock Knowledge Base Retrieve API
│   │   │   ├── guardrails.py          # local / Bedrock Guardrails
│   │   │   ├── llm_service.py         # Bedrock Converse / Anthropic / OpenAI / none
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
│       ├── seed_manual_context.py     # Load actor/role context CSV
│       ├── export_kb_documents.py     # S3 export + Knowledge Base sync
│       └── create_bedrock_guardrail.py
│   └── tests/                         # pytest; fakes for every AWS call
├── eval/
│   ├── datasets/                      # retrieval.jsonl (67), guardrails.jsonl (20)
│   ├── metrics.py                     # Hit@k, Recall@k, MRR, nDCG
│   ├── judge.py                       # LLM-as-judge faithfulness
│   ├── run_eval.py                    # config comparison + quality gates
│   └── results/latest.md
├── docs/aws_setup.md
├── frontend/
│   └── streamlit_app.py               # Full Streamlit UI
├── data/
│   └── manual/
│       └── actor_role_context.csv     # Partial memory enrichment data
├── .github/workflows/ci.yml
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
| `LLM_PROVIDER` | No (default: none) | `bedrock` \| `anthropic` \| `openai` \| `none` |
| `BEDROCK_LLM_MODEL_ID` | If using Bedrock | Any Converse-compatible model or inference profile ID |
| `ANTHROPIC_API_KEY` | If using Anthropic | Your Anthropic API key |
| `AWS_REGION` / `AWS_PROFILE` | For Bedrock | Standard AWS credential chain |
| `DATABASE_URL` | No (default: SQLite) | PostgreSQL URL for production |
| `VECTOR_DB_PROVIDER` | No (default: chroma) | `chroma` or `pgvector` |
| `EMBEDDING_PROVIDER` | No (default: local) | `local` \| `bedrock_titan` \| `bedrock_cohere` |
| `RETRIEVER` | No (default: local) | `local` \| `bedrock_kb` (+ `BEDROCK_KB_ID`) |
| `SEARCH_MODE` | No (default: hybrid) | `vector` \| `hybrid` |
| `RERANKER` | No (default: none) | `none` \| `cross_encoder` \| `bedrock` |
| `GUARDRAIL_PROVIDER` | No (default: local) | `none` \| `local` \| `bedrock` (+ `BEDROCK_GUARDRAIL_ID`) |

The full list is in [.env.example](.env.example).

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

> Built **CineRaga AI**, an agentic RAG movie recommender for Telugu and Indian cinema (LangGraph, FastAPI, Amazon Bedrock). Added hybrid BM25 + vector search over ChromaDB/pgvector with reranking, which raised first-stage Hit@1 from 0.64 to 0.81 on a 67-query labeled eval set (MRR 0.79 → 0.89). Integrated Bedrock (Converse API, Titan/Cohere embeddings, Knowledge Bases, Rerank) behind config switches. Added input/output guardrails (prompt-attack blocking, PII masking, contextual grounding) and a CI-gated evaluation harness (Hit@k, MRR, nDCG, LLM-as-judge faithfulness).

---

## 🔮 Future Improvements

- [ ] React frontend with richer UI
- [ ] Wikipedia/Wikidata plot enrichment
- [ ] IMDb non-commercial dataset integration  
- [ ] Voice search input
- [ ] Telugu script queries: measure `bedrock_cohere` against MiniLM (`make eval-aws`)
- [ ] Fix agent issues surfaced by the eval: exclude the reference movie for "similar" queries; route negations as searches
- [ ] Group recommendation mode
- [ ] Sentiment analysis from reviews
- [ ] Data pipeline on AWS: S3 → Parquet → Glue/Athena; IaC with Terraform or CDK

---

## 📜 License

MIT License — see LICENSE file.
