"""app/main.py — FastAPI application entry point."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.database import init_db
from app.utils.logging import get_logger
from app.api import routes_recommend, routes_movies, routes_feedback, routes_memory, routes_health

logger = get_logger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("CineRaga AI starting up...")
    init_db()
    try:
        from app.services.embedding_service import get_embedding_service
        emb = get_embedding_service()
        emb._load_model()
        logger.info("Embedding model loaded.")
    except Exception as e:
        logger.warning(f"Embedding model preload failed (non-fatal): {e}")
    logger.info("CineRaga AI ready.")
    yield
    logger.info("CineRaga AI shutting down...")


def create_app() -> FastAPI:
    app = FastAPI(
        title="CineRaga AI",
        description="Agentic RAG-based Indian Movie Recommendation System",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes_health.router, tags=["health"])
    app.include_router(routes_recommend.router, prefix="/api", tags=["recommend"])
    app.include_router(routes_movies.router, prefix="/api", tags=["movies"])
    app.include_router(routes_feedback.router, prefix="/api", tags=["feedback"])
    app.include_router(routes_memory.router, prefix="/api", tags=["memory"])

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error(f"Unhandled error: {exc}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.app_host, port=settings.app_port, reload=True)
