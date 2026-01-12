/**
 * API client for PolyRAG backend
 */

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api';

export interface Document {
  id: string;
  title: string;
  source: string;
  doc_type: string;
  chunk_count: number;
  created_at: string;
  metadata: Record<string, any>;
}

export interface QueryRequest {
  query: string;
  top_k?: number;
  retrieval_mode?: 'semantic' | 'keyword' | 'hybrid';
  semantic_weight?: number;
  keyword_weight?: number;
  similarity_threshold?: number;
  rerank?: boolean;
}

export interface RetrievalSource {
  retriever: string;
  score: number;
  rank: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  content: string;
  chunk_index: number;
  sources: RetrievalSource[];
  final_score: number;
  final_rank: number;
  document_title: string;
  document_source: string;
  metadata: Record<string, any>;
}

export interface QueryResponse {
  query: string;
  retrieval_mode: string;
  top_k: number;
  results: RetrievedChunk[];
  semantic_count: number;
  keyword_count: number;
  total_candidates: number;
  retrieval_time_ms: number;
  config: Record<string, any>;
}

export interface IngestionRequest {
  title: string;
  content: string;
  source: string;
  doc_type?: 'text' | 'pdf' | 'markdown' | 'code';
  chunk_size?: number;
  chunk_overlap?: number;
  metadata?: Record<string, any>;
}

export interface IngestionResponse {
  document_id: string;
  chunk_count: number;
  embedding_count: number;
  status: 'success' | 'partial' | 'failed';
  message: string;
  processing_time_ms: number;
}

export interface SystemStats {
  document_count: number;
  chunk_count: number;
  embedding_dimension: number;
  vector_store_type: string;
  embedding_model: string;
}

/**
 * API Client
 */
export const api = {
  // System endpoints
  async getHealth() {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (!res.ok) throw new Error('Failed to fetch health');
    return res.json();
  },

  async getStats(): Promise<SystemStats> {
    const res = await fetch(`${API_BASE_URL}/stats`);
    if (!res.ok) throw new Error('Failed to fetch stats');
    return res.json();
  },

  // Ingestion endpoints
  async ingestDocument(data: IngestionRequest): Promise<IngestionResponse> {
    const res = await fetch(`${API_BASE_URL}/ingest/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) {
      const error = await res.json();
      throw new Error(error.detail || 'Failed to ingest document');
    }
    return res.json();
  },

  async listDocuments(): Promise<Document[]> {
    const res = await fetch(`${API_BASE_URL}/ingest/documents`);
    if (!res.ok) throw new Error('Failed to list documents');
    return res.json();
  },

  async deleteDocument(documentId: string): Promise<void> {
    const res = await fetch(`${API_BASE_URL}/ingest/documents/${documentId}`, {
      method: 'DELETE',
    });
    if (!res.ok) throw new Error('Failed to delete document');
  },

  // Query endpoints
  async query(request: QueryRequest): Promise<QueryResponse> {
    const res = await fetch(`${API_BASE_URL}/query/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!res.ok) {
      const error = await res.json();
      throw new Error(error.detail || 'Failed to query');
    }
    return res.json();
  },

  async getRetrieverStats() {
    const res = await fetch(`${API_BASE_URL}/query/retrievers/stats`);
    if (!res.ok) throw new Error('Failed to fetch retriever stats');
    return res.json();
  },

  // Evaluation endpoints
  async evaluateRetrieval(dataset: any[], strategy: string, topK: number) {
    const res = await fetch(`${API_BASE_URL}/eval/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ 
        evaluation_dataset: dataset,
        retrieval_mode: strategy,
        top_k: topK
      }),
    });
    if (!res.ok) {
      const error = await res.json();
      throw new Error(error.detail || 'Failed to run evaluation');
    }
    return res.json();
  },

  async getEvaluationHistory() {
    const res = await fetch(`${API_BASE_URL}/eval/history`);
    if (!res.ok) throw new Error('Failed to fetch evaluation history');
    return res.json();
  },
};

// Convenience functions
export async function ingestDocument(title: string, content: string) {
  return api.ingestDocument({
    title,
    content,
    source: 'manual_upload',
    doc_type: 'text',
  });
}

export async function getDocuments() {
  return api.listDocuments();
}

export async function queryDocuments(
  query: string,
  strategy: 'semantic' | 'keyword' | 'hybrid',
  topK: number = 5
) {
  const response = await api.query({
    query,
    retrieval_mode: strategy,
    top_k: topK,
  });

  // Transform to match frontend expectations
  return {
    query: response.query,
    retrieval_strategy: response.retrieval_mode,
    chunks: response.results.map(r => ({
      chunk_id: r.chunk_id,
      content: r.content,
      score: r.final_score,
      document_title: r.document_title,
      chunk_index: r.chunk_index,
      metadata: r.metadata,
      retrieval_sources: r.sources,
    })),
    retrieval_time_seconds: response.retrieval_time_ms / 1000,
    explanation: {
      semantic_results: response.semantic_count,
      keyword_results: response.keyword_count,
      final_ranking_method: response.retrieval_mode === 'hybrid' ? 'RRF + Weighted Fusion' : response.retrieval_mode,
      weights_used: response.config,
    },
  };
}

export async function evaluateRetrieval(
  dataset: any[],
  strategy: 'semantic' | 'keyword' | 'hybrid',
  topK: number = 5
) {
  const response = await api.evaluateRetrieval(dataset, strategy, topK);
  
  // Transform to match frontend expectations
  return {
    strategy: response.retrieval_mode || strategy,
    metrics: response.metrics,
    per_query_results: response.per_query_results || [],
    total_queries: response.total_queries || dataset.length,
    average_retrieval_time: response.average_retrieval_time_seconds || 0,
  };
}

