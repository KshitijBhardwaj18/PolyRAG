"""
Document ingestion endpoints
"""
from fastapi import APIRouter, HTTPException
from typing import List
from uuid import UUID

from backend.models.schemas import (
    IngestionRequest,
    IngestionResponse,
    DocumentResponse,
    DocumentDetail
)
from backend.ingestion.processor import DocumentProcessor
from backend.db.database import get_db_context
from backend.db.models import Document
from loguru import logger

router = APIRouter()
processor = DocumentProcessor()


@router.post("/", response_model=IngestionResponse)
async def ingest_document(request: IngestionRequest):
    """
    Ingest a document
    
    - Chunks the document
    - Stores in database
    - Generates embeddings
    - Indexes in vector store
    """
    try:
        response = processor.ingest_document(
            request=request,
            generate_embeddings=True
        )
        return response
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", response_model=List[DocumentResponse])
async def list_documents(limit: int = 100, offset: int = 0):
    """List all documents"""
    try:
        with get_db_context() as db:
            documents = (
                db.query(Document)
                .order_by(Document.created_at.desc())
                .offset(offset)
                .limit(limit)
                .all()
            )
        
        return [
            DocumentResponse(
                id=doc.id,
                title=doc.title,
                source=doc.source,
                doc_type=doc.doc_type,
                chunk_count=doc.chunk_count,
                created_at=doc.created_at,
                metadata=doc.metadata or {}
            )
            for doc in documents
        ]
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/{document_id}", response_model=DocumentDetail)
async def get_document(document_id: UUID):
    """Get document details"""
    try:
        with get_db_context() as db:
            doc = db.query(Document).filter(Document.id == str(document_id)).first()
            
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found")
            
            return DocumentDetail(
                id=doc.id,
                title=doc.title,
                source=doc.source,
                doc_type=doc.doc_type,
                chunk_count=doc.chunk_count,
                created_at=doc.created_at,
                metadata=doc.metadata or {},
                content=doc.content
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}")
async def delete_document(document_id: UUID):
    """Delete a document"""
    try:
        success = processor.delete_document(document_id)
        
        if not success:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Also delete from vector store
        from backend.vectorstore import get_vector_store
        vector_store = get_vector_store()
        vector_store.delete_by_document_id(str(document_id))
        
        # Rebuild BM25 index
        from backend.retrieval.keyword import get_keyword_retriever
        keyword_retriever = get_keyword_retriever()
        keyword_retriever.rebuild_index()
        
        return {"message": "Document deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))

