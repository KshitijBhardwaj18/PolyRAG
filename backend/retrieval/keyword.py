"""
Keyword-based retrieval using BM25
"""
from typing import List, Dict, Any, Optional
import pickle
from pathlib import Path
from loguru import logger

from rank_bm25 import BM25Okapi
from backend.db.database import get_db_context
from backend.db.models import Chunk, Document
from backend.config import settings


class KeywordRetriever:
    """
    Keyword-based retrieval using BM25 algorithm
    """
    
    def __init__(self):
        """Initialize keyword retriever"""
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        self.corpus: List[List[str]] = []  # Tokenized documents
        
        # Try to load existing index
        self._load_or_build_index()
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization
        
        For production, consider:
        - Language-specific tokenization
        - Stopword removal
        - Stemming/lemmatization
        """
        # Simple whitespace + lowercase tokenization
        return text.lower().split()
    
    def _load_or_build_index(self):
        """Load existing BM25 index or build from database"""
        index_path = Path(settings.vector_store_path) / "bm25_index.pkl"
        
        if index_path.exists():
            try:
                logger.info("Loading existing BM25 index")
                with open(index_path, "rb") as f:
                    data = pickle.load(f)
                    self.bm25 = data["bm25"]
                    self.chunk_ids = data["chunk_ids"]
                    self.corpus = data["corpus"]
                logger.info(f"Loaded BM25 index with {len(self.chunk_ids)} documents")
            except Exception as e:
                logger.warning(f"Failed to load BM25 index: {e}. Building new index.")
                self._build_index()
        else:
            logger.info("Building new BM25 index from database")
            self._build_index()
    
    def _build_index(self):
        """Build BM25 index from all chunks in database"""
        with get_db_context() as db:
            chunks = db.query(Chunk).all()
            
            if not chunks:
                logger.warning("No chunks found in database")
                self.bm25 = None
                self.chunk_ids = []
                self.corpus = []
                return
            
            logger.info(f"Building BM25 index from {len(chunks)} chunks")
            
            self.chunk_ids = [chunk.id for chunk in chunks]
            self.corpus = [self._tokenize(chunk.content) for chunk in chunks]
            
            # Build BM25 index
            self.bm25 = BM25Okapi(self.corpus)
            
            logger.info(f"Built BM25 index with {len(self.chunk_ids)} documents")
    
    def rebuild_index(self):
        """Force rebuild of BM25 index"""
        logger.info("Rebuilding BM25 index")
        self._build_index()
        self.persist()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using BM25 keyword matching
        
        Args:
            query: Query string
            top_k: Number of results to return
            score_threshold: Minimum BM25 score threshold
        
        Returns:
            List of retrieved chunks with metadata and scores
        """
        if not self.bm25 or not self.chunk_ids:
            logger.warning("BM25 index is empty")
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        # Get BM25 scores
        logger.info(f"Computing BM25 scores for query: {query[:100]}...")
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = scores.argsort()[::-1][:top_k]
        
        # Filter by threshold and collect results
        results = []
        for rank, idx in enumerate(top_indices):
            score = float(scores[idx])
            
            if score < score_threshold:
                continue
            
            chunk_id = self.chunk_ids[idx]
            results.append((chunk_id, score, rank + 1))
        
        if not results:
            logger.info("No results above threshold")
            return []
        
        # Enrich with database data
        enriched_results = self._enrich_results(results)
        
        logger.info(f"Retrieved {len(enriched_results)} chunks via keyword search")
        return enriched_results
    
    def _enrich_results(
        self,
        results: List[tuple[str, float, int]]
    ) -> List[Dict[str, Any]]:
        """
        Enrich search results with chunk and document data
        
        Args:
            results: List of (chunk_id, score, rank) tuples
        
        Returns:
            List of enriched result dicts
        """
        if not results:
            return []
        
        chunk_ids = [chunk_id for chunk_id, _, _ in results]
        
        with get_db_context() as db:
            # Fetch chunks and documents
            chunks = (
                db.query(Chunk, Document)
                .join(Document, Chunk.document_id == Document.id)
                .filter(Chunk.id.in_(chunk_ids))
                .all()
            )
            
            # Create lookup map
            chunk_map = {chunk.id: (chunk, doc) for chunk, doc in chunks}
        
        # Build enriched results maintaining BM25 rank order
        enriched = []
        for chunk_id, score, rank in results:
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
                "retriever": "keyword",
                "score": score,
                "rank": rank,
                
                # Document metadata
                "document_title": document.title,
                "document_source": document.source,
                "document_type": document.doc_type,
                
                # Additional metadata
                "metadata": chunk.metadata or {}
            })
        
        return enriched
    
    def add_chunks(self, chunk_ids: List[str], contents: List[str]):
        """
        Add new chunks to the BM25 index
        
        Args:
            chunk_ids: List of chunk IDs
            contents: List of chunk contents
        """
        if len(chunk_ids) != len(contents):
            raise ValueError("chunk_ids and contents must have same length")
        
        # Tokenize new contents
        new_corpus = [self._tokenize(content) for content in contents]
        
        # Add to existing corpus
        self.chunk_ids.extend(chunk_ids)
        self.corpus.extend(new_corpus)
        
        # Rebuild BM25 index
        self.bm25 = BM25Okapi(self.corpus)
        
        logger.info(f"Added {len(chunk_ids)} chunks to BM25 index")
    
    def persist(self):
        """Persist BM25 index to disk"""
        if not self.bm25:
            logger.warning("No BM25 index to persist")
            return
        
        index_path = Path(settings.vector_store_path)
        index_path.mkdir(parents=True, exist_ok=True)
        
        filepath = index_path / "bm25_index.pkl"
        
        with open(filepath, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "chunk_ids": self.chunk_ids,
                "corpus": self.corpus
            }, f)
        
        logger.info(f"Persisted BM25 index to {filepath}")
    
    def clear(self):
        """Clear BM25 index"""
        self.bm25 = None
        self.chunk_ids = []
        self.corpus = []
        logger.info("Cleared BM25 index")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics"""
        return {
            "type": "keyword",
            "algorithm": "BM25Okapi",
            "document_count": len(self.chunk_ids),
            "corpus_size": len(self.corpus),
            "indexed": self.bm25 is not None
        }


# Singleton instance
_keyword_retriever: Optional[KeywordRetriever] = None


def get_keyword_retriever() -> KeywordRetriever:
    """Get or create global keyword retriever instance"""
    global _keyword_retriever
    if _keyword_retriever is None:
        _keyword_retriever = KeywordRetriever()
    return _keyword_retriever

