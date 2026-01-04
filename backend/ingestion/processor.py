"""
Document ingestion processor
"""
from typing import List, Dict, Any
from uuid import UUID
import time
from loguru import logger

from backend.config import settings
from backend.db.database import get_db_context
from backend.db.models import Document, Chunk
from backend.ingestion.chunker import TextChunker, CodeChunker
from backend.models.schemas import IngestionRequest, IngestionResponse


class DocumentProcessor:
    """Handles document ingestion and chunking"""
    
    def __init__(self):
        self.text_chunker = TextChunker(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap
        )
        self.code_chunker = CodeChunker(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap
        )
    
    def ingest_document(
        self,
        request: IngestionRequest,
        generate_embeddings: bool = True
    ) -> IngestionResponse:
        """
        Ingest a document: chunk, store in DB, and optionally generate embeddings
        
        Args:
            request: Ingestion request with document data
            generate_embeddings: Whether to generate embeddings immediately
        
        Returns:
            IngestionResponse with status and metadata
        """
        start_time = time.time()
        
        try:
            # Select appropriate chunker
            chunker = self._select_chunker(request.doc_type, request)
            
            # Chunk the document
            chunks = chunker.chunk_text(request.content)
            
            if not chunks:
                return IngestionResponse(
                    document_id=UUID(int=0),  # Invalid UUID
                    chunk_count=0,
                    embedding_count=0,
                    status="failed",
                    message="No chunks generated from document",
                    processing_time_ms=(time.time() - start_time) * 1000
                )
            
            # Store in database
            document_id = self._store_document(request, chunks)
            
            # Generate embeddings if requested
            embedding_count = 0
            if generate_embeddings:
                try:
                    from backend.embeddings.embedder import EmbeddingService
                    embedder = EmbeddingService()
                    embedding_count = embedder.embed_chunks(document_id)
                    logger.info(f"Generated {embedding_count} embeddings for document {document_id}")
                except Exception as e:
                    logger.warning(f"Failed to generate embeddings: {e}")
                    # Continue anyway, embeddings can be generated later
            
            processing_time = (time.time() - start_time) * 1000
            
            logger.info(
                f"Ingested document {document_id}: "
                f"{len(chunks)} chunks, {embedding_count} embeddings, "
                f"{processing_time:.2f}ms"
            )
            
            return IngestionResponse(
                document_id=document_id,
                chunk_count=len(chunks),
                embedding_count=embedding_count,
                status="success",
                message=f"Successfully ingested document with {len(chunks)} chunks",
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error ingesting document: {e}", exc_info=True)
            processing_time = (time.time() - start_time) * 1000
            
            return IngestionResponse(
                document_id=UUID(int=0),
                chunk_count=0,
                embedding_count=0,
                status="failed",
                message=f"Ingestion failed: {str(e)}",
                processing_time_ms=processing_time
            )
    
    def _select_chunker(
        self,
        doc_type: str,
        request: IngestionRequest
    ) -> TextChunker:
        """Select appropriate chunker based on document type"""
        # Override chunk size/overlap if provided
        chunk_size = request.chunk_size or settings.chunk_size
        overlap = request.chunk_overlap or settings.chunk_overlap
        
        if doc_type == "code":
            return CodeChunker(chunk_size=chunk_size, overlap=overlap)
        else:
            return TextChunker(chunk_size=chunk_size, overlap=overlap)
    
    def _store_document(
        self,
        request: IngestionRequest,
        chunks: List[Dict[str, Any]]
    ) -> UUID:
        """
        Store document and chunks in database
        
        Args:
            request: Original ingestion request
            chunks: List of chunk dicts with content and metadata
        
        Returns:
            UUID of created document
        """
        with get_db_context() as db:
            # Create document
            document = Document(
                title=request.title,
                source=request.source,
                doc_type=request.doc_type,
                content=request.content,
                metadata=request.metadata,
                chunk_count=len(chunks)
            )
            db.add(document)
            db.flush()  # Get document ID
            
            # Create chunks
            chunk_objects = []
            for chunk_data in chunks:
                chunk = Chunk(
                    document_id=document.id,
                    content=chunk_data["content"],
                    chunk_index=chunk_data["metadata"]["chunk_index"],
                    char_count=chunk_data["metadata"]["char_count"],
                    metadata=chunk_data["metadata"]
                )
                chunk_objects.append(chunk)
            
            db.add_all(chunk_objects)
            db.commit()
            
            logger.info(f"Stored document {document.id} with {len(chunks)} chunks")
            return UUID(document.id)
    
    def delete_document(self, document_id: UUID) -> bool:
        """
        Delete a document and all its chunks
        
        Args:
            document_id: UUID of document to delete
        
        Returns:
            True if deleted, False if not found
        """
        with get_db_context() as db:
            document = db.query(Document).filter(Document.id == str(document_id)).first()
            if not document:
                return False
            
            # Cascading delete will remove chunks automatically
            db.delete(document)
            db.commit()
            
            logger.info(f"Deleted document {document_id}")
            return True
    
    def get_document(self, document_id: UUID) -> Document | None:
        """Retrieve a document by ID"""
        with get_db_context() as db:
            return db.query(Document).filter(Document.id == str(document_id)).first()
    
    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Document]:
        """List all documents with pagination"""
        with get_db_context() as db:
            return db.query(Document).offset(offset).limit(limit).all()
    
    def get_document_chunks(self, document_id: UUID) -> List[Chunk]:
        """Get all chunks for a document"""
        with get_db_context() as db:
            return (
                db.query(Chunk)
                .filter(Chunk.document_id == str(document_id))
                .order_by(Chunk.chunk_index)
                .all()
            )

