"""
Vector store implementation using FAISS
"""
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import faiss
import pickle
import os
from pathlib import Path
from loguru import logger

from backend.config import settings


class VectorStore:
    """
    FAISS-based vector store for semantic search
    """
    
    def __init__(
        self,
        dimension: Optional[int] = None,
        persist_path: Optional[str] = None
    ):
        """
        Initialize vector store
        
        Args:
            dimension: Embedding dimension (default from settings)
            persist_path: Path to persist index (default from settings)
        """
        self.dimension = dimension or settings.embedding_dimension
        self.persist_path = persist_path or settings.vector_store_path
        
        # Initialize FAISS index
        self.index: Optional[faiss.Index] = None
        self.chunk_ids: List[str] = []  # Maps index position to chunk ID
        self.metadatas: List[Dict[str, Any]] = []
        
        # Try to load existing index
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing index or create new one"""
        index_path = Path(self.persist_path)
        faiss_file = index_path / "index.faiss"
        metadata_file = index_path / "metadata.pkl"
        
        if faiss_file.exists() and metadata_file.exists():
            try:
                logger.info(f"Loading existing FAISS index from {self.persist_path}")
                self.index = faiss.read_index(str(faiss_file))
                
                with open(metadata_file, "rb") as f:
                    data = pickle.load(f)
                    self.chunk_ids = data["chunk_ids"]
                    self.metadatas = data["metadatas"]
                
                logger.info(f"Loaded index with {len(self.chunk_ids)} vectors")
            except Exception as e:
                logger.warning(f"Failed to load index: {e}. Creating new index.")
                self._create_new_index()
        else:
            logger.info("Creating new FAISS index")
            self._create_new_index()
    
    def _create_new_index(self):
        """Create a new FAISS index"""
        # Use IndexFlatL2 for exact search with L2 distance
        # For cosine similarity, we normalize vectors before adding
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunk_ids = []
        self.metadatas = []
    
    def add_embeddings(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Add embeddings to the vector store
        
        Args:
            embeddings: numpy array of shape (n, dimension)
            chunk_ids: List of chunk IDs corresponding to embeddings
            metadatas: Optional list of metadata dicts
        """
        if embeddings.shape[0] != len(chunk_ids):
            raise ValueError("Number of embeddings must match number of chunk_ids")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} "
                f"does not match index dimension {self.dimension}"
            )
        
        # Normalize embeddings for cosine similarity
        embeddings_normalized = self._normalize_embeddings(embeddings)
        
        # Add to FAISS index
        self.index.add(embeddings_normalized)
        
        # Store chunk IDs and metadata
        self.chunk_ids.extend(chunk_ids)
        
        if metadatas:
            self.metadatas.extend(metadatas)
        else:
            self.metadatas.extend([{}] * len(chunk_ids))
        
        logger.info(f"Added {len(chunk_ids)} embeddings to vector store")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        threshold: Optional[float] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for similar vectors
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            threshold: Optional similarity threshold (0-1, higher is more similar)
        
        Returns:
            List of (chunk_id, similarity_score, metadata) tuples
        """
        if self.index.ntotal == 0:
            logger.warning("Vector store is empty")
            return []
        
        # Reshape and normalize query
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_normalized = self._normalize_embeddings(query_embedding)
        
        # Search
        # Note: FAISS returns L2 distances, we convert to cosine similarity
        # For normalized vectors: cosine_sim = 1 - (L2_dist^2 / 2)
        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_normalized, k)
        
        # Convert distances to similarity scores
        similarities = self._distance_to_similarity(distances[0])
        
        results = []
        for idx, (faiss_idx, similarity) in enumerate(zip(indices[0], similarities)):
            # Filter by threshold
            if threshold is not None and similarity < threshold:
                continue
            
            if faiss_idx < len(self.chunk_ids):
                chunk_id = self.chunk_ids[faiss_idx]
                metadata = self.metadatas[faiss_idx] if faiss_idx < len(self.metadatas) else {}
                results.append((chunk_id, float(similarity), metadata))
        
        return results
    
    def delete_by_document_id(self, document_id: str):
        """
        Delete all embeddings for a document
        
        Note: FAISS doesn't support efficient deletion, so we rebuild the index
        """
        logger.info(f"Deleting embeddings for document {document_id}")
        
        # Find indices to keep
        keep_indices = []
        new_chunk_ids = []
        new_metadatas = []
        
        for i, metadata in enumerate(self.metadatas):
            if metadata.get("document_id") != document_id:
                keep_indices.append(i)
                new_chunk_ids.append(self.chunk_ids[i])
                new_metadatas.append(metadata)
        
        if len(keep_indices) == len(self.chunk_ids):
            logger.info("No embeddings found for document")
            return
        
        # Rebuild index
        if keep_indices:
            # Extract vectors for kept indices
            vectors = np.zeros((len(keep_indices), self.dimension), dtype=np.float32)
            for new_idx, old_idx in enumerate(keep_indices):
                vectors[new_idx] = self.index.reconstruct(old_idx)
            
            # Create new index
            self._create_new_index()
            self.index.add(vectors)
            self.chunk_ids = new_chunk_ids
            self.metadatas = new_metadatas
        else:
            # All vectors deleted, create empty index
            self._create_new_index()
        
        logger.info(f"Deleted embeddings. Remaining: {len(self.chunk_ids)}")
    
    def persist(self):
        """Persist index and metadata to disk"""
        index_path = Path(self.persist_path)
        index_path.mkdir(parents=True, exist_ok=True)
        
        faiss_file = index_path / "index.faiss"
        metadata_file = index_path / "metadata.pkl"
        
        # Save FAISS index
        faiss.write_index(self.index, str(faiss_file))
        
        # Save metadata
        with open(metadata_file, "wb") as f:
            pickle.dump({
                "chunk_ids": self.chunk_ids,
                "metadatas": self.metadatas
            }, f)
        
        logger.info(f"Persisted vector store to {self.persist_path}")
    
    def clear(self):
        """Clear all data from vector store"""
        self._create_new_index()
        logger.info("Cleared vector store")
    
    @staticmethod
    def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length for cosine similarity"""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    @staticmethod
    def _distance_to_similarity(distances: np.ndarray) -> np.ndarray:
        """
        Convert L2 distances to cosine similarity scores
        For normalized vectors: similarity = 1 - (distance^2 / 2)
        """
        return 1.0 - (distances ** 2) / 2.0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "chunk_count": len(self.chunk_ids),
            "metadata_count": len(self.metadatas)
        }
    
    def __len__(self) -> int:
        """Return number of vectors in store"""
        return self.index.ntotal if self.index else 0


# Global singleton
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get or create global vector store instance"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store

