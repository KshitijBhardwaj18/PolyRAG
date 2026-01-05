"""
Embedding service with OpenAI and local model support
"""
from typing import List, Optional
from abc import ABC, abstractmethod
import numpy as np
from loguru import logger

from backend.config import settings
from backend.db.database import get_db_context
from backend.db.models import Chunk
from uuid import UUID


class BaseEmbedder(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query
        
        Args:
            query: Query string
            
        Returns:
            numpy array of shape (embedding_dim,)
        """
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding dimension"""
        pass


class LocalEmbedder(BaseEmbedder):
    """Local embedding using sentence-transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize local embedding model
        
        Args:
            model_name: HuggingFace model name
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install it with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        logger.info(f"Loading local embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self._dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Dimension: {self._dimension}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts"""
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32
        )
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query"""
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return embedding
    
    @property
    def dimension(self) -> int:
        return self._dimension


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI embedding service"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-embedding-3-small"
    ):
        """
        Initialize OpenAI embedder
        
        Args:
            api_key: OpenAI API key (if None, uses settings)
            model: OpenAI embedding model name
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai is required for OpenAI embeddings. "
                "Install it with: pip install openai"
            )
        
        self.api_key = api_key or settings.openai_api_key
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        
        # Set dimension based on model
        if "text-embedding-3-small" in model:
            self._dimension = 1536
        elif "text-embedding-3-large" in model:
            self._dimension = 3072
        elif "text-embedding-ada-002" in model:
            self._dimension = 1536
        else:
            self._dimension = 1536  # Default
        
        logger.info(f"Initialized OpenAI embedder with model: {model}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts"""
        if not texts:
            return np.array([])
        
        # OpenAI has a limit on batch size, process in chunks if needed
        max_batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), max_batch_size):
            batch = texts[i:i + max_batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query"""
        response = self.client.embeddings.create(
            input=[query],
            model=self.model
        )
        return np.array(response.data[0].embedding)
    
    @property
    def dimension(self) -> int:
        return self._dimension


class EmbeddingService:
    """
    Main embedding service that manages embedder selection and caching
    """
    
    def __init__(self):
        """Initialize embedding service based on configuration"""
        self.embedder = self._create_embedder()
    
    def _create_embedder(self) -> BaseEmbedder:
        """Create appropriate embedder based on settings"""
        if settings.embedding_provider == "openai":
            logger.info("Using OpenAI embeddings")
            return OpenAIEmbedder(
                api_key=settings.openai_api_key,
                model=settings.embedding_model
            )
        else:
            logger.info("Using local embeddings")
            return LocalEmbedder(model_name=settings.embedding_model)
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of text strings
            
        Returns:
            numpy array of embeddings
        """
        try:
            return self.embedder.embed_texts(texts)
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}", exc_info=True)
            raise
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query
        
        Args:
            query: Query string
            
        Returns:
            numpy array embedding
        """
        try:
            return self.embedder.embed_query(query)
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}", exc_info=True)
            raise
    
    def embed_chunks(self, document_id: UUID) -> int:
        """
        Generate embeddings for all chunks of a document
        
        This will be called after ingestion to populate the vector store.
        The actual vector store insertion is handled by the vector store module.
        
        Args:
            document_id: UUID of the document
            
        Returns:
            Number of chunks embedded
        """
        with get_db_context() as db:
            chunks = (
                db.query(Chunk)
                .filter(Chunk.document_id == str(document_id))
                .order_by(Chunk.chunk_index)
                .all()
            )
            
            if not chunks:
                logger.warning(f"No chunks found for document {document_id}")
                return 0
            
            # Extract text content
            texts = [chunk.content for chunk in chunks]
            chunk_ids = [chunk.id for chunk in chunks]
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(texts)} chunks")
            embeddings = self.embed_texts(texts)
            
            # Store in vector store
            from backend.vectorstore.store import VectorStore
            vector_store = VectorStore()
            vector_store.add_embeddings(
                embeddings=embeddings,
                chunk_ids=chunk_ids,
                metadatas=[
                    {
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "char_count": chunk.char_count
                    }
                    for chunk in chunks
                ]
            )
            
            logger.info(f"Stored {len(embeddings)} embeddings in vector store")
            return len(embeddings)
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension"""
        return self.embedder.dimension


# Global singleton instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get or create global embedding service instance"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service

