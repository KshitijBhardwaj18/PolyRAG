"""
Semantic retrieval using vector embeddings
"""
from typing import List, Dict, Any, Optional
from uuid import UUID
from loguru import logger

from backend.embeddings import get_embedding_service
from backend.vectorstore import get_vector_store
from backend.db.database import get_db_context
from backend.db.models import Chunk, Document
from backend.config import settings


class SemanticRetriever:
    """
    Semantic retrieval using vector similarity search
    """
    
    def __init__(self):
        """Initialize semantic retriever"""
        self.embedder = get_embedding_service()
        self.vector_store = get_vector_store()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        similarity_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using semantic similarity
        
        Args:
            query: Query string
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (0-1)
        
        Returns:
            List of retrieved chunks with metadata and scores
        """
        # Generate query embedding
        logger.info(f"Generating query embedding for: {query[:100]}...")
        query_embedding = self.embedder.embed_query(query)
        
        # Search vector store
        logger.info(f"Searching vector store (top_k={top_k}, threshold={similarity_threshold})")
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=similarity_threshold
        )
        
        if not results:
            logger.info("No results found")
            return []
        
        # Enrich results with chunk and document data
        chunk_ids = [chunk_id for chunk_id, _, _ in results]
        enriched_results = self._enrich_results(results)
        
        logger.info(f"Retrieved {len(enriched_results)} chunks via semantic search")
        return enriched_results
    
    def _enrich_results(
        self,
        results: List[tuple[str, float, Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """
        Enrich search results with chunk and document data from database
        
        Args:
            results: List of (chunk_id, score, metadata) from vector store
        
        Returns:
            List of enriched result dicts
        """
        if not results:
            return []
        
        chunk_ids = [chunk_id for chunk_id, _, _ in results]
        
        with get_db_context() as db:
            # Fetch chunks and documents in one query with join
            chunks = (
                db.query(Chunk, Document)
                .join(Document, Chunk.document_id == Document.id)
                .filter(Chunk.id.in_(chunk_ids))
                .all()
            )
            
            # Create lookup map
            chunk_map = {chunk.id: (chunk, doc) for chunk, doc in chunks}
        
        # Build enriched results maintaining order from vector search
        enriched = []
        for rank, (chunk_id, score, vector_metadata) in enumerate(results):
            if chunk_id not in chunk_map:
                logger.warning(f"Chunk {chunk_id} not found in database")
                continue
            
            chunk, document = chunk_map[chunk_id]
            
            enriched.append({
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "content": chunk.content,
                "chunk_index": chunk.chunk_index,
                "char_count": chunk.char_count,
                
                # Retrieval metadata
                "retriever": "semantic",
                "score": score,
                "rank": rank + 1,
                
                # Document metadata
                "document_title": document.title,
                "document_source": document.source,
                "document_type": document.doc_type,
                
                # Additional metadata
                "metadata": chunk.metadata or {}
            })
        
        return enriched
    
    def retrieve_by_document(
        self,
        query: str,
        document_id: UUID,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from a specific document
        
        Args:
            query: Query string
            document_id: Filter results to this document
            top_k: Number of results
        
        Returns:
            List of retrieved chunks from the document
        """
        # Get all results, then filter
        all_results = self.retrieve(
            query=query,
            top_k=top_k * 5,  # Get more to account for filtering
            similarity_threshold=0.0  # No threshold for document-specific search
        )
        
        # Filter by document_id
        filtered = [
            r for r in all_results
            if r["document_id"] == str(document_id)
        ][:top_k]
        
        logger.info(f"Retrieved {len(filtered)} chunks from document {document_id}")
        return filtered
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics"""
        return {
            "type": "semantic",
            "vector_store_stats": self.vector_store.get_stats(),
            "embedding_dimension": self.embedder.dimension,
            "embedding_model": settings.embedding_model
        }


# Singleton instance
_semantic_retriever: Optional[SemanticRetriever] = None


def get_semantic_retriever() -> SemanticRetriever:
    """Get or create global semantic retriever instance"""
    global _semantic_retriever
    if _semantic_retriever is None:
        _semantic_retriever = SemanticRetriever()
    return _semantic_retriever

