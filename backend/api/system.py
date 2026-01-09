"""
System endpoints for health check and stats
"""
from fastapi import APIRouter
from sqlalchemy import func

from backend.models.schemas import HealthResponse, StatsResponse
from backend.db.database import get_db_context
from backend.db.models import Document, Chunk
from backend.vectorstore import get_vector_store
from backend.embeddings import get_embedding_service
from backend.config import settings
from backend import __version__

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    components = {}
    
    # Check database
    try:
        with get_db_context() as db:
            db.query(Document).first()
        components["database"] = "up"
    except Exception:
        components["database"] = "down"
    
    # Check vector store
    try:
        vector_store = get_vector_store()
        vector_store.get_stats()
        components["vector_store"] = "up"
    except Exception:
        components["vector_store"] = "down"
    
    # Check embedder
    try:
        embedder = get_embedding_service()
        _ = embedder.dimension
        components["embedder"] = "up"
    except Exception:
        components["embedder"] = "down"
    
    # Determine overall status
    if all(status == "up" for status in components.values()):
        status = "healthy"
    elif any(status == "up" for status in components.values()):
        status = "degraded"
    else:
        status = "unhealthy"
    
    return HealthResponse(
        status=status,
        version=__version__,
        components=components
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get system statistics"""
    with get_db_context() as db:
        document_count = db.query(func.count(Document.id)).scalar() or 0
        chunk_count = db.query(func.count(Chunk.id)).scalar() or 0
    
    embedder = get_embedding_service()
    
    return StatsResponse(
        document_count=document_count,
        chunk_count=chunk_count,
        embedding_dimension=embedder.dimension,
        vector_store_type=settings.vector_store_type,
        embedding_model=settings.embedding_model
    )

