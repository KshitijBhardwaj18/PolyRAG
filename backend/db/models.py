"""
SQLAlchemy ORM Models
"""
from sqlalchemy import Column, String, Integer, DateTime, Text, ForeignKey, JSON, Float
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

from backend.db.database import Base


def generate_uuid():
    """Generate UUID for primary keys"""
    return str(uuid.uuid4())


class Document(Base):
    """Document table - stores metadata about ingested documents"""
    __tablename__ = "documents"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    title = Column(String(500), nullable=False, index=True)
    source = Column(String(1000), nullable=False)
    doc_type = Column(String(50), nullable=False, default="text")
    content = Column(Text, nullable=False)
    
    # Metadata
    metadata = Column(JSON, default=dict)
    chunk_count = Column(Integer, default=0)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Document(id={self.id}, title={self.title})>"


class Chunk(Base):
    """Chunk table - stores text chunks from documents"""
    __tablename__ = "chunks"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    
    # Content
    content = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    
    # Statistics
    char_count = Column(Integer, nullable=False)
    
    # Metadata
    metadata = Column(JSON, default=dict)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationships
    document = relationship("Document", back_populates="chunks")
    
    # Indexes
    __table_args__ = (
        # Index for efficient lookups
        # Note: Add index on document_id, chunk_index for sorting
    )
    
    def __repr__(self):
        return f"<Chunk(id={self.id}, doc_id={self.document_id}, index={self.chunk_index})>"


class Query(Base):
    """Query table - stores query history and results for analytics"""
    __tablename__ = "queries"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    query_text = Column(Text, nullable=False)
    retrieval_mode = Column(String(50), nullable=False)
    
    # Results
    result_count = Column(Integer, default=0)
    retrieval_time_ms = Column(Float, nullable=False)
    
    # Configuration
    config = Column(JSON, default=dict)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    def __repr__(self):
        return f"<Query(id={self.id}, text={self.query_text[:50]})>"


class Evaluation(Base):
    """Evaluation table - stores evaluation runs and metrics"""
    __tablename__ = "evaluations"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    dataset_name = Column(String(200), nullable=False)
    retrieval_mode = Column(String(50), nullable=False)
    
    # Metrics
    avg_recall_at_5 = Column(Float)
    avg_precision_at_5 = Column(Float)
    avg_mrr = Column(Float)
    avg_map = Column(Float)
    
    # Configuration
    config = Column(JSON, default=dict)
    
    # Results
    query_count = Column(Integer, nullable=False)
    full_results = Column(JSON, default=dict)  # Store detailed results
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    evaluation_time_ms = Column(Float)
    
    def __repr__(self):
        return f"<Evaluation(id={self.id}, dataset={self.dataset_name})>"

