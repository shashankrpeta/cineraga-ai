# CineRaga AI — Makefile
.PHONY: help setup install init-db seed embed run-backend run-frontend \
        ingest-tmdb ingest-tmdb-quick build-docs seed-context \
        docker-up docker-down docker-logs test clean

help:
	@echo "CineRaga AI — Available commands:"
	@echo ""
	@echo "  FIRST-TIME SETUP (no API keys needed):"
	@echo "  setup          Copy .env.example → .env"
	@echo "  install        Install Python dependencies"
	@echo "  init-db        Create database tables"
	@echo "  seed           Load sample movies + manual cast context"
	@echo "  build-docs     Build rich search documents"
	@echo "  embed          Generate embeddings and index to ChromaDB"
	@echo "  quickstart     Run full local setup pipeline"
	@echo ""
	@echo "  RUNNING:"
	@echo "  run-backend    Start FastAPI backend (localhost:8000)"
	@echo "  run-frontend   Start Streamlit frontend (localhost:8501)"
	@echo ""
	@echo "  OPTIONAL (requires TMDB API key):"
	@echo "  ingest-tmdb         Fetch Telugu+Hindi movies from TMDB"
	@echo "  ingest-tmdb-quick   Quick fetch (5 pages per language)"
	@echo "  seed-context        Reload actor/role CSV"
	@echo ""
	@echo "  DOCKER:"
	@echo "  docker-up      Start full stack with Docker Compose"
	@echo "  docker-down    Stop Docker Compose stack"
	@echo ""
	@echo "  OTHER:"
	@echo "  test           Run tests"
	@echo "  clean          Remove pycache and .pyc files"

setup:
	@if [ ! -f .env ]; then cp .env.example .env; echo "✅ .env created. Edit it with your API keys."; else echo ".env already exists."; fi

install:
	pip install -r backend/requirements.txt
	pip install streamlit==1.39.0 requests==2.32.3

init-db:
	cd backend && python scripts/init_db.py

seed-movies:
	cd backend && python scripts/seed_sample_movies.py

seed-context:
	cd backend && python scripts/seed_manual_context.py

enrich:
	cd backend && python scripts/enrich_movies.py

seed: seed-movies seed-context
	@echo "✅ Sample data loaded."

build-docs:
	cd backend && python scripts/build_search_documents.py

embed:
	cd backend && python scripts/generate_embeddings.py

quickstart: init-db seed build-docs embed
	@echo ""
	@echo "✅ Setup complete! Now run:"
	@echo "   Terminal 1: make run-backend"
	@echo "   Terminal 2: make run-frontend"
	@echo "   Open: http://localhost:8501"

run-backend:
	cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
	cd frontend && streamlit run streamlit_app.py --server.port 8501

ingest-tmdb:
	cd backend && python scripts/ingest_tmdb.py --languages te hi ta ml kn --start-year 2000 --end-year 2026

ingest-tmdb-quick:
	cd backend && python scripts/ingest_tmdb.py --languages te hi --start-year 2020 --end-year 2026 --max-pages 5

full-pipeline: ingest-tmdb build-docs seed-context embed
	@echo "✅ Full data pipeline complete."

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f backend

test:
	cd backend && python -m pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "✅ Cleaned."
