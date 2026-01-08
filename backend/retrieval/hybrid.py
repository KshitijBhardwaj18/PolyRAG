"""
Hybrid retrieval combining semantic and keyword search
"""
from typing import List, Dict, Any, Optional, Set
from loguru import logger

from backend.retrieval.semantic import get_semantic_retriever
from backend.retrieval.keyword import get_keyword_retriever
from backend.ranking.fusion import reciprocal_rank_fusion, weighted_score_fusion
from backend.config import settings


class HybridRetriever:
    """
    Hybrid retrieval combining semantic vector search and keyword BM25
    """
    
    def __init__(
        self,
        semantic_weight: Optional[float] = None,
        keyword_weight: Optional[float] = None
    ):
        """
        Initialize hybrid retriever
        
        Args:
            semantic_weight: Weight for semantic scores (default from settings)
            keyword_weight: Weight for keyword scores (default from settings)
        """
        self.semantic_retriever = get_semantic_retriever()
        self.keyword_retriever = get_keyword_retriever()
        
        self.semantic_weight = semantic_weight or settings.semantic_weight
        self.keyword_weight = keyword_weight or settings.keyword_weight
        
        # Normalize weights
        total_weight = self.semantic_weight + self.keyword_weight
        if total_weight > 0:
            self.semantic_weight /= total_weight
            self.keyword_weight /= total_weight
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        fusion_method: str = "weighted",
        rerank: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieve using hybrid approach
        
        Args:
            query: Query string
            top_k: Number of final results to return
            fusion_method: "weighted" or "rrf" (Reciprocal Rank Fusion)
            rerank: Whether to apply reranking (future: cross-encoder)
        
        Returns:
            List of retrieved chunks with explainability
        """
        # Retrieve from both sources
        # Get more candidates than top_k to allow for fusion
        candidate_k = top_k * 3
        
        logger.info(f"Hybrid retrieval: fetching {candidate_k} candidates from each retriever")
        
        semantic_results = self.semantic_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            similarity_threshold=0.0  # No threshold, we'll handle in fusion
        )
        
        keyword_results = self.keyword_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            score_threshold=0.0
        )
        
        logger.info(
            f"Retrieved {len(semantic_results)} semantic + "
            f"{len(keyword_results)} keyword candidates"
        )
        
        # Fuse results
        if fusion_method == "rrf":
            fused_results = self._fuse_rrf(semantic_results, keyword_results, top_k)
        else:  # weighted
            fused_results = self._fuse_weighted(semantic_results, keyword_results, top_k)
        
        # Add explainability metadata
        fused_results = self._add_explainability(
            fused_results,
            semantic_results,
            keyword_results
        )
        
        # Optional reranking
        if rerank and len(fused_results) > 1:
            # Placeholder for cross-encoder reranking
            # For now, results are already ranked by fusion
            pass
        
        logger.info(f"Final hybrid results: {len(fused_results)} chunks")
        return fused_results[:top_k]
    
    def _fuse_weighted(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Fuse results using weighted score combination
        
        Args:
            semantic_results: Results from semantic retrieval
            keyword_results: Results from keyword retrieval
            top_k: Number of results to return
        
        Returns:
            Fused and ranked results
        """
        return weighted_score_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            semantic_weight=self.semantic_weight,
            keyword_weight=self.keyword_weight,
            top_k=top_k
        )
    
    def _fuse_rrf(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Fuse results using Reciprocal Rank Fusion
        
        Args:
            semantic_results: Results from semantic retrieval
            keyword_results: Results from keyword retrieval
            top_k: Number of results to return
        
        Returns:
            Fused and ranked results
        """
        return reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            top_k=top_k,
            k=60  # RRF parameter
        )
    
    def _add_explainability(
        self,
        fused_results: List[Dict[str, Any]],
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Add explainability metadata showing which retrievers contributed
        
        Args:
            fused_results: Results after fusion
            semantic_results: Original semantic results
            keyword_results: Original keyword results
        
        Returns:
            Results with added explainability
        """
        # Build lookup maps
        semantic_map = {r["chunk_id"]: r for r in semantic_results}
        keyword_map = {r["chunk_id"]: r for r in keyword_results}
        
        # Add source information
        for result in fused_results:
            chunk_id = result["chunk_id"]
            sources = []
            
            if chunk_id in semantic_map:
                sources.append({
                    "retriever": "semantic",
                    "score": semantic_map[chunk_id]["score"],
                    "rank": semantic_map[chunk_id]["rank"]
                })
            
            if chunk_id in keyword_map:
                sources.append({
                    "retriever": "keyword",
                    "score": keyword_map[chunk_id]["score"],
                    "rank": keyword_map[chunk_id]["rank"]
                })
            
            result["sources"] = sources
            result["retriever"] = "hybrid"
            
            # Add explanation
            if len(sources) == 2:
                result["explanation"] = f"Found by both semantic (rank {sources[0]['rank']}) and keyword (rank {sources[1]['rank']}) search"
            elif sources and sources[0]["retriever"] == "semantic":
                result["explanation"] = f"Found by semantic search only (rank {sources[0]['rank']})"
            elif sources:
                result["explanation"] = f"Found by keyword search only (rank {sources[0]['rank']})"
            else:
                result["explanation"] = "Unknown source"
        
        return fused_results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics"""
        return {
            "type": "hybrid",
            "semantic_weight": self.semantic_weight,
            "keyword_weight": self.keyword_weight,
            "semantic_stats": self.semantic_retriever.get_stats(),
            "keyword_stats": self.keyword_retriever.get_stats()
        }


# Singleton instance
_hybrid_retriever: Optional[HybridRetriever] = None


def get_hybrid_retriever() -> HybridRetriever:
    """Get or create global hybrid retriever instance"""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever

