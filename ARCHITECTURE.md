# PolyRAG Architecture

## System Overview

PolyRAG is a production-grade RAG system built with clear separation of concerns and swappable components.

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend (Next.js)                    │
│  ┌──────────┐  ┌──────────┐  ┌────────────────┐        │
│  │  Ingest  │  │  Query   │  │  Evaluation    │        │
│  │   Page   │  │   Page   │  │   Dashboard    │        │
│  └──────────┘  └──────────┘  └────────────────┘        │
└─────────────────────────────────────────────────────────┘
                        │
                        │ HTTP/REST
                        ▼
┌─────────────────────────────────────────────────────────┐
│                  Backend (FastAPI)                       │
│  ┌──────────────────────────────────────────────────┐   │
│  │              API Layer                           │   │
│  │  /ingest  /query  /eval  /system                │   │
│  └──────────────────────────────────────────────────┘   │
│                        │                                 │
│  ┌─────────────────────┼──────────────────────────┐     │
│  │                     │                           │     │
│  ▼                     ▼                           ▼     │
│ ┌──────────┐    ┌──────────────┐         ┌──────────┐  │
│ │Ingestion │    │  Retrieval   │         │Evaluation│  │
│ │ Pipeline │    │    Layer     │         │  Engine  │  │
│ └──────────┘    └──────────────┘         └──────────┘  │
│      │          │     │      │                 │        │
│      │          │     │      │                 │        │
│      ▼          ▼     ▼      ▼                 ▼        │
│  ┌────────┐  ┌────┐ ┌────┐ ┌────┐         ┌────────┐  │
│  │Chunker │  │Sem │ │KW  │ │Hyb │         │Metrics │  │
│  │Embedder│  │    │ │BM25│ │RRF │         │        │  │
│  └────────┘  └────┘ └────┘ └────┘         └────────┘  │
│      │          │            │                          │
└──────┼──────────┼────────────┼──────────────────────────┘
       │          │            │
       ▼          ▼            ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│PostgreSQL│  │  Vector  │  │  BM25    │
│ Metadata │  │  Store   │  │  Index   │
│          │  │ (FAISS)  │  │ (Memory) │
└──────────┘  └──────────┘  └──────────┘
```

## Core Components

### 1. Ingestion Pipeline

**Purpose**: Convert raw documents into searchable chunks with embeddings

**Flow**:
```
Document → Chunker → Embedder → Storage
                                   ├─> Postgres (metadata)
                                   ├─> Vector Store (embeddings)
                                   └─> BM25 Index (tokens)
```

**Key Files**:
- `backend/ingestion/chunker.py` - Text chunking with overlap
- `backend/ingestion/processor.py` - Document processing orchestration
- `backend/embeddings/embedder.py` - Embedding generation

**Chunking Strategy**:
- Fixed-size chunks with character overlap
- Preserves context across boundaries
- Configurable size (default: 500 chars, 100 overlap)

### 2. Retrieval Layer

**Purpose**: Find relevant chunks using multiple strategies

#### 2.1 Semantic Retriever

**Algorithm**:
```python
query_embedding = embed(query)
results = vector_store.similarity_search(query_embedding, top_k)
scores = cosine_similarity(query_embedding, result_embeddings)
```

**Key Features**:
- Dense vector representation
- Cosine similarity scoring
- Efficient with FAISS indexing
- Good for conceptual matches

**Implementation**: `backend/retrieval/semantic.py`

#### 2.2 Keyword Retriever (BM25)

**Algorithm**:
```python
BM25 Score = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / 
             (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

where:
- qi = query term i
- f(qi, D) = frequency of qi in document D
- |D| = document length
- avgdl = average document length
- k1, b = tuning parameters
```

**Key Features**:
- Sparse representation
- TF-IDF based scoring
- Length normalization
- Good for exact term matches

**Implementation**: `backend/retrieval/keyword.py`

#### 2.3 Hybrid Retriever

**Fusion Strategies**:

1. **Reciprocal Rank Fusion (RRF)**:
```python
RRF_score(d) = Σ 1 / (k + rank_r(d))
where:
- d = document
- r = retriever
- k = constant (typically 60)
```

2. **Weighted Score Fusion**:
```python
final_score = (w_sem * semantic_score) + (w_kw * keyword_score)
normalized_score = (score - min) / (max - min)
```

**Key Features**:
- Combines strengths of both retrievers
- Configurable weights
- Deduplication of results
- Best overall performance

**Implementation**: `backend/retrieval/hybrid.py`, `backend/ranking/fusion.py`

### 3. Evaluation Engine

**Purpose**: Measure retrieval quality with standard IR metrics

**Metrics Implemented**:

#### Recall@K
```python
recall = len(relevant_in_topK) / len(total_relevant)
```
Measures coverage of relevant documents.

#### Precision@K
```python
precision = len(relevant_in_topK) / K
```
Measures accuracy of top-K results.

#### Mean Reciprocal Rank (MRR)
```python
MRR = (1 / N) * Σ (1 / rank_first_relevant_i)
```
Measures ranking quality of first relevant result.

#### Mean Average Precision (MAP)
```python
AP = (1 / |relevant|) * Σ (Precision@k * rel(k))
MAP = (1 / |queries|) * Σ AP_q
```
Comprehensive measure across all positions.

**Implementation**: `backend/evaluation/metrics.py`, `backend/evaluation/evaluator.py`

### 4. API Layer

**RESTful Endpoints**:

```
POST /api/ingest/              - Ingest a document
GET  /api/ingest/documents     - List all documents
DELETE /api/ingest/documents/{id} - Delete a document

POST /api/query/               - Query the system
GET  /api/query/retrievers/stats - Get retriever statistics

POST /api/eval/run             - Run evaluation
GET  /api/eval/history         - Get evaluation history

GET  /api/health               - Health check
GET  /api/stats                - System statistics
```

**Implementation**: `backend/api/`

## Data Flow Examples

### Document Ingestion

```
1. User uploads document via /api/ingest/
2. Document is chunked (500 char chunks, 100 overlap)
3. Each chunk gets:
   - UUID
   - Metadata (document_id, chunk_index, position)
4. Embeddings generated (batched, 32 at a time)
5. Storage:
   - Postgres: Document + Chunk metadata
   - Vector Store: Embeddings
   - BM25: Token index
6. Return: document_id, chunk_count, processing_time
```

### Query Execution (Hybrid)

```
1. User submits query via /api/query/
2. Parallel retrieval:
   - Semantic: Query → Embed → Vector Search → Top 10
   - Keyword: Query → Tokenize → BM25 → Top 10
3. Hybrid Fusion:
   - Apply RRF to rankings
   - Apply weighted score fusion
   - Deduplicate results
   - Sort by final score
4. Return: Top K chunks with:
   - Content and metadata
   - Final score and rank
   - Source retrievers and their scores
   - Explanation (why this ranking)
```

### Evaluation Run

```
1. User provides evaluation dataset:
   [{"query": "...", "relevant_chunks": ["id1", "id2"]}, ...]
2. For each query:
   - Run retrieval (semantic/keyword/hybrid)
   - Compare retrieved vs relevant chunks
   - Calculate per-query metrics
3. Aggregate metrics:
   - Average across all queries
   - Compute MRR, MAP, etc.
4. Store evaluation run in database
5. Return: Metrics + per-query breakdown
```

## Database Schema

### Documents Table
```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY,
    title VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    content TEXT NOT NULL,
    chunk_count INTEGER,
    created_at TIMESTAMP,
    metadata JSONB
);
```

### Chunks Table
```sql
CREATE TABLE chunks (
    id UUID PRIMARY KEY,
    document_id UUID REFERENCES documents(id),
    content TEXT NOT NULL,
    chunk_index INTEGER,
    start_char INTEGER,
    end_char INTEGER,
    embedding_id VARCHAR,  -- Reference to vector store
    created_at TIMESTAMP,
    metadata JSONB
);
```

### Evaluation Runs Table
```sql
CREATE TABLE evaluation_runs (
    id UUID PRIMARY KEY,
    retrieval_mode VARCHAR NOT NULL,
    top_k INTEGER,
    metrics JSONB,
    per_query_results JSONB,
    total_queries INTEGER,
    created_at TIMESTAMP
);
```

## Configuration Management

**Centralized Config**: `backend/config.py`

```python
class Settings(BaseSettings):
    # Database
    database_url: str
    
    # Embeddings
    embedding_provider: str = "local"
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Vector Store
    vector_store_type: str = "faiss"
    
    # Retrieval
    default_top_k: int = 5
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
```

**Environment Override**: All settings can be overridden via environment variables.

## Design Patterns

### 1. Abstraction Pattern
- Abstract base classes for Retriever, VectorStore
- Easy to swap implementations (FAISS ↔ ChromaDB)

### 2. Factory Pattern
- Document processor factory based on doc_type
- Retriever factory based on retrieval_mode

### 3. Dependency Injection
- FastAPI's dependency system for DB sessions
- Clean separation of concerns

### 4. Repository Pattern
- Database operations abstracted in repositories
- Easier testing and maintenance

## Performance Considerations

### Batching
- Embeddings generated in batches (32 chunks)
- Reduces API calls and improves throughput

### Caching
- Embedding model loaded once, reused
- Vector index kept in memory

### Async Operations
- FastAPI async endpoints where applicable
- Non-blocking I/O for better concurrency

### Indexing
- FAISS for fast approximate nearest neighbor search
- O(log n) complexity for vector search
- BM25 with inverted index for keyword search

## Testing Strategy

### Unit Tests
- Individual component testing
- Mock external dependencies
- Test edge cases

### Integration Tests
- API endpoint testing
- Database operations
- End-to-end retrieval

### Evaluation Tests
- Validate metric calculations
- Test with known datasets
- Regression testing

## Deployment Architecture

### Docker Compose (Development/Demo)
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Frontend   │────▶│   Backend   │────▶│  Postgres   │
│  (Next.js)  │     │  (FastAPI)  │     │  (Database) │
│   Port 3000 │     │  Port 8000  │     │  Port 5432  │
└─────────────┘     └─────────────┘     └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   Vector    │
                    │   Store     │
                    │  (Volume)   │
                    └─────────────┘
```

### Production (Future)
- Kubernetes deployment
- Separate vector DB service (Pinecone/Weaviate)
- Redis for caching
- Load balancer for API
- CDN for frontend

## Future Enhancements

1. **Context Graph**: Parent-child chunk relationships
2. **Advanced Reranking**: Cross-encoder models
3. **Query Expansion**: Synonym expansion, reformulation
4. **Multi-modal**: Image and table support
5. **Streaming**: Real-time response streaming
6. **Caching**: Redis for query results
7. **A/B Testing**: Compare retrieval strategies
8. **Monitoring**: Prometheus + Grafana

