"""
Pydantic v2 Schemas for API requests/responses
"""
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal, Any
from datetime import datetime
from uuid import UUID


# ============================================================================
# Document Schemas
# ============================================================================

class DocumentCreate(BaseModel):
    """Schema for creating a new document"""
    title: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., min_length=1)
    source: str = Field(..., description="Source file or URL")
    doc_type: Literal["text", "pdf", "markdown", "code"] = Field(default="text")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    """Schema for document response"""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    title: str
    source: str
    doc_type: str
    chunk_count: int
    created_at: datetime
    metadata: dict[str, Any]


class DocumentDetail(DocumentResponse):
    """Detailed document response with content"""
    content: str


# ============================================================================
# Chunk Schemas
# ============================================================================

class ChunkResponse(BaseModel):
    """Schema for chunk response"""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    document_id: UUID
    content: str
    chunk_index: int
    char_count: int
    metadata: dict[str, Any]


# ============================================================================
# Query Schemas
# ============================================================================

class QueryRequest(BaseModel):
    """Schema for query request"""
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    retrieval_mode: Literal["semantic", "keyword", "hybrid"] = Field(default="hybrid")
    semantic_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    keyword_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    rerank: bool = Field(default=True)


class RetrievalSource(BaseModel):
    """Information about which retriever surfaced a result"""
    retriever: Literal["semantic", "keyword", "hybrid"]
    score: float
    rank: int


class RetrievedChunk(BaseModel):
    """A retrieved chunk with explainability"""
    chunk_id: UUID
    document_id: UUID
    content: str
    chunk_index: int
    
    # Explainability
    sources: list[RetrievalSource] = Field(
        description="Which retrievers surfaced this chunk"
    )
    final_score: float = Field(description="Final hybrid/reranked score")
    final_rank: int = Field(description="Final position in results")
    
    # Metadata
    document_title: str
    document_source: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Schema for query response with full explainability"""
    query: str
    retrieval_mode: str
    top_k: int
    
    # Results
    results: list[RetrievedChunk]
    
    # Explainability
    semantic_count: int = Field(description="Chunks from semantic retrieval")
    keyword_count: int = Field(description="Chunks from keyword retrieval")
    total_candidates: int = Field(description="Total candidates before reranking")
    
    # Performance
    retrieval_time_ms: float
    
    # Configuration used
    config: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# Ingestion Schemas
# ============================================================================

class IngestionRequest(BaseModel):
    """Schema for document ingestion request"""
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    source: str
    doc_type: Literal["text", "pdf", "markdown", "code"] = Field(default="text")
    chunk_size: int | None = Field(default=None, ge=100, le=2000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=500)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionResponse(BaseModel):
    """Response after document ingestion"""
    document_id: UUID
    chunk_count: int
    embedding_count: int
    status: Literal["success", "partial", "failed"]
    message: str
    processing_time_ms: float


# ============================================================================
# Evaluation Schemas
# ============================================================================

class EvaluationQuery(BaseModel):
    """Single query for evaluation"""
    query: str
    relevant_doc_ids: list[UUID] = Field(description="Ground truth document IDs")
    relevant_chunk_ids: list[UUID] | None = Field(
        default=None,
        description="Optional: specific chunk IDs"
    )


class EvaluationDataset(BaseModel):
    """Dataset for evaluation"""
    name: str
    queries: list[EvaluationQuery]


class EvaluationMetrics(BaseModel):
    """Evaluation metrics for a single query"""
    query: str
    
    # Retrieval metrics
    recall_at_k: dict[int, float] = Field(description="Recall@1, @5, @10")
    precision_at_k: dict[int, float] = Field(description="Precision@1, @5, @10")
    mrr: float = Field(description="Mean Reciprocal Rank")
    map_score: float = Field(description="Mean Average Precision")
    
    # Context metrics
    retrieved_count: int
    relevant_retrieved: int
    
    # Optional: LLM-based metrics
    faithfulness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    relevance_score: float | None = Field(default=None, ge=0.0, le=1.0)


class EvaluationReport(BaseModel):
    """Full evaluation report"""
    dataset_name: str
    query_count: int
    retrieval_mode: str
    
    # Aggregated metrics
    avg_recall_at_k: dict[int, float]
    avg_precision_at_k: dict[int, float]
    avg_mrr: float
    avg_map: float
    
    # Optional LLM metrics
    avg_faithfulness: float | None = None
    avg_relevance: float | None = None
    
    # Per-query details
    query_results: list[EvaluationMetrics]
    
    # Configuration
    config: dict[str, Any]
    evaluation_time_ms: float


# ============================================================================
# System Schemas
# ============================================================================

class HealthResponse(BaseModel):
    """Health check response"""
    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    components: dict[str, Literal["up", "down"]] = Field(
        description="Status of each component (db, vector_store, embedder)"
    )


class StatsResponse(BaseModel):
    """System statistics"""
    document_count: int
    chunk_count: int
    embedding_dimension: int
    vector_store_type: str
    embedding_model: str

