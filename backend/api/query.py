"""
Query endpoints for retrieval
"""
from fastapi import APIRouter, HTTPException
from loguru import logger
import time

from backend.models.schemas import QueryRequest, QueryResponse, RetrievedChunk, RetrievalSource
from backend.retrieval.semantic import get_semantic_retriever
from backend.retrieval.keyword import get_keyword_retriever
from backend.retrieval.hybrid import get_hybrid_retriever
from backend.config import settings

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system
    
    Supports three retrieval modes:
    - semantic: Vector similarity search
    - keyword: BM25 keyword search
    - hybrid: Combined semantic + keyword with fusion
    
    Returns enriched results with explainability
    """
    start_time = time.time()
    
    try:
        # Select retriever based on mode
        if request.retrieval_mode == "semantic":
            retriever = get_semantic_retriever()
            results = retriever.retrieve(
                query=request.query,
                top_k=request.top_k,
                similarity_threshold=request.similarity_threshold
            )
            semantic_count = len(results)
            keyword_count = 0
            
        elif request.retrieval_mode == "keyword":
            retriever = get_keyword_retriever()
            results = retriever.retrieve(
                query=request.query,
                top_k=request.top_k,
                score_threshold=0.0
            )
            semantic_count = 0
            keyword_count = len(results)
            
        else:  # hybrid
            retriever = get_hybrid_retriever()
            
            # Override weights if provided
            if request.semantic_weight is not None and request.keyword_weight is not None:
                retriever.semantic_weight = request.semantic_weight
                retriever.keyword_weight = request.keyword_weight
            
            results = retriever.retrieve(
                query=request.query,
                top_k=request.top_k,
                fusion_method="weighted",  # or "rrf"
                rerank=request.rerank
            )
            
            # Count sources
            semantic_count = sum(
                1 for r in results
                if any(s["retriever"] == "semantic" for s in r.get("sources", []))
            )
            keyword_count = sum(
                1 for r in results
                if any(s["retriever"] == "keyword" for s in r.get("sources", []))
            )
        
        retrieval_time = (time.time() - start_time) * 1000
        
        # Convert to response schema
        retrieved_chunks = []
        for result in results:
            # Build sources list
            sources = []
            if "sources" in result:
                sources = [
                    RetrievalSource(
                        retriever=s["retriever"],
                        score=s["score"],
                        rank=s["rank"]
                    )
                    for s in result["sources"]
                ]
            else:
                # Single-mode retrieval
                sources = [
                    RetrievalSource(
                        retriever=result["retriever"],
                        score=result["score"],
                        rank=result["rank"]
                    )
                ]
            
            chunk = RetrievedChunk(
                chunk_id=result["chunk_id"],
                document_id=result["document_id"],
                content=result["content"],
                chunk_index=result["chunk_index"],
                sources=sources,
                final_score=result.get("final_score", result["score"]),
                final_rank=result.get("final_rank", result["rank"]),
                document_title=result["document_title"],
                document_source=result["document_source"],
                metadata=result.get("metadata", {})
            )
            retrieved_chunks.append(chunk)
        
        return QueryResponse(
            query=request.query,
            retrieval_mode=request.retrieval_mode,
            top_k=request.top_k,
            results=retrieved_chunks,
            semantic_count=semantic_count,
            keyword_count=keyword_count,
            total_candidates=len(results),
            retrieval_time_ms=retrieval_time,
            config={
                "similarity_threshold": request.similarity_threshold,
                "semantic_weight": request.semantic_weight or settings.semantic_weight,
                "keyword_weight": request.keyword_weight or settings.keyword_weight,
                "rerank": request.rerank
            }
        )
        
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retrievers/stats")
async def get_retriever_stats():
    """Get statistics about all retrievers"""
    try:
        semantic_retriever = get_semantic_retriever()
        keyword_retriever = get_keyword_retriever()
        hybrid_retriever = get_hybrid_retriever()
        
        return {
            "semantic": semantic_retriever.get_stats(),
            "keyword": keyword_retriever.get_stats(),
            "hybrid": hybrid_retriever.get_stats()
        }
    except Exception as e:
        logger.error(f"Error getting retriever stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

