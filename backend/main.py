"""
PolyRAG FastAPI Application
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from loguru import logger
import sys
from contextlib import asynccontextmanager

from backend.config import settings
from backend.db.database import init_db, get_db
from backend import __version__

# Configure logger
logger.remove()
logger.add(
    sys.stderr,
    level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info("Starting PolyRAG application")
    init_db()
    logger.info("Database initialized")
    yield
    # Shutdown
    logger.info("Shutting down PolyRAG application")


# Create FastAPI app
app = FastAPI(
    title="PolyRAG",
    description="Production-grade Multi-Retrieval RAG System",
    version=__version__,
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import routers
from backend.api import ingestion, query, evaluation, system

# Register routers
app.include_router(system.router, prefix="/api", tags=["System"])
app.include_router(ingestion.router, prefix="/api/ingest", tags=["Ingestion"])
app.include_router(query.router, prefix="/api/query", tags=["Query"])
app.include_router(evaluation.router, prefix="/api/eval", tags=["Evaluation"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "PolyRAG",
        "version": __version__,
        "description": "Production-grade Multi-Retrieval RAG System",
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )

