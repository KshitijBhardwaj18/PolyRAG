"""Embedding generation and management"""
from backend.embeddings.embedder import (
    EmbeddingService,
    get_embedding_service,
    BaseEmbedder,
    LocalEmbedder,
    OpenAIEmbedder
)

__all__ = [
    "EmbeddingService",
    "get_embedding_service",
    "BaseEmbedder",
    "LocalEmbedder",
    "OpenAIEmbedder"
]

