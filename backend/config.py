"""
Configuration management using Pydantic v2 Settings
"""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    """Application settings"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    
    # Database
    database_url: str = Field(
        default="sqlite:///./polyrag.db",
        description="Database connection URL"
    )
    
    # OpenAI
    openai_api_key: str | None = Field(default=None, description="OpenAI API key")
    
    # Embedding Configuration
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model name"
    )
    embedding_provider: Literal["local", "openai"] = Field(
        default="local",
        description="Embedding provider"
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding dimension (384 for MiniLM, 1536 for OpenAI)"
    )
    
    # Vector Store
    vector_store_type: Literal["faiss", "qdrant"] = Field(
        default="faiss",
        description="Vector store type"
    )
    vector_store_path: str = Field(
        default="./data/vector_store",
        description="Vector store persistence path"
    )
    
    # Chunking
    chunk_size: int = Field(default=500, description="Text chunk size")
    chunk_overlap: int = Field(default=100, description="Chunk overlap")
    
    # Retrieval
    top_k: int = Field(default=10, description="Number of results to retrieve")
    semantic_weight: float = Field(default=0.7, description="Semantic search weight")
    keyword_weight: float = Field(default=0.3, description="Keyword search weight")
    similarity_threshold: float = Field(
        default=0.5,
        description="Minimum similarity threshold"
    )
    
    # Logging
    log_level: str = Field(default="INFO", description="Logging level")
    
    # LLM Configuration (for evaluation)
    llm_provider: Literal["openai", "local"] = Field(
        default="openai",
        description="LLM provider for evaluation"
    )
    llm_model: str = Field(default="gpt-4", description="LLM model name")
    llm_temperature: float = Field(default=0.0, description="LLM temperature")


# Global settings instance
settings = Settings()

