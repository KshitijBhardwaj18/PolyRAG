"""
Score fusion methods for combining retrieval results
"""
from typing import List, Dict, Any
import numpy as np
from loguru import logger


def weighted_score_fusion(
    semantic_results: List[Dict[str, Any]],
    keyword_results: List[Dict[str, Any]],
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
    top_k: int = 10
) -> List[Dict[str, Any]]:
    """
    Combine results using weighted score fusion
    
    Args:
        semantic_results: Results from semantic retrieval with 'score' field
        keyword_results: Results from keyword retrieval with 'score' field
        semantic_weight: Weight for semantic scores
        keyword_weight: Weight for keyword scores
        top_k: Number of results to return
    
    Returns:
        Fused and ranked results
    """
    # Normalize weights
    total_weight = semantic_weight + keyword_weight
    if total_weight > 0:
        semantic_weight /= total_weight
        keyword_weight /= total_weight
    
    # Normalize scores to [0, 1] range for each retriever
    semantic_normalized = _normalize_scores(semantic_results)
    keyword_normalized = _normalize_scores(keyword_results)
    
    # Combine scores
    combined_scores: Dict[str, float] = {}
    chunk_data: Dict[str, Dict[str, Any]] = {}
    
    # Add semantic scores
    for result in semantic_normalized:
        chunk_id = result["chunk_id"]
        score = result["normalized_score"]
        combined_scores[chunk_id] = semantic_weight * score
        chunk_data[chunk_id] = result
    
    # Add keyword scores
    for result in keyword_normalized:
        chunk_id = result["chunk_id"]
        score = result["normalized_score"]
        
        if chunk_id in combined_scores:
            # Chunk found by both retrievers
            combined_scores[chunk_id] += keyword_weight * score
        else:
            # Chunk found only by keyword retriever
            combined_scores[chunk_id] = keyword_weight * score
            chunk_data[chunk_id] = result
    
    # Sort by combined score
    sorted_chunks = sorted(
        combined_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]
    
    # Build result list
    results = []
    for rank, (chunk_id, final_score) in enumerate(sorted_chunks, 1):
        if chunk_id not in chunk_data:
            continue
        
        result = chunk_data[chunk_id].copy()
        result["final_score"] = float(final_score)
        result["final_rank"] = rank
        results.append(result)
    
    logger.info(f"Weighted fusion: combined {len(results)} results")
    return results


def reciprocal_rank_fusion(
    semantic_results: List[Dict[str, Any]],
    keyword_results: List[Dict[str, Any]],
    top_k: int = 10,
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Combine results using Reciprocal Rank Fusion (RRF)
    
    RRF score for a document = sum(1 / (k + rank_i)) for each retriever i
    
    Reference: "Reciprocal Rank Fusion outperforms Condorcet and 
    individual Rank Learning Methods" (Cormack et al., 2009)
    
    Args:
        semantic_results: Results from semantic retrieval
        keyword_results: Results from keyword retrieval
        top_k: Number of results to return
        k: RRF parameter (typically 60)
    
    Returns:
        Fused and ranked results
    """
    rrf_scores: Dict[str, float] = {}
    chunk_data: Dict[str, Dict[str, Any]] = {}
    
    # Process semantic results
    for result in semantic_results:
        chunk_id = result["chunk_id"]
        rank = result["rank"]
        
        rrf_scores[chunk_id] = 1.0 / (k + rank)
        chunk_data[chunk_id] = result
    
    # Process keyword results
    for result in keyword_results:
        chunk_id = result["chunk_id"]
        rank = result["rank"]
        
        if chunk_id in rrf_scores:
            rrf_scores[chunk_id] += 1.0 / (k + rank)
        else:
            rrf_scores[chunk_id] = 1.0 / (k + rank)
            chunk_data[chunk_id] = result
    
    # Sort by RRF score
    sorted_chunks = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]
    
    # Build result list
    results = []
    for rank, (chunk_id, rrf_score) in enumerate(sorted_chunks, 1):
        if chunk_id not in chunk_data:
            continue
        
        result = chunk_data[chunk_id].copy()
        result["final_score"] = float(rrf_score)
        result["final_rank"] = rank
        results.append(result)
    
    logger.info(f"RRF fusion: combined {len(results)} results")
    return results


def _normalize_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalize scores to [0, 1] range using min-max normalization
    
    Args:
        results: Results with 'score' field
    
    Returns:
        Results with added 'normalized_score' field
    """
    if not results:
        return []
    
    scores = np.array([r["score"] for r in results])
    
    # Min-max normalization
    min_score = scores.min()
    max_score = scores.max()
    
    if max_score - min_score < 1e-6:
        # All scores are the same
        normalized = np.ones_like(scores)
    else:
        normalized = (scores - min_score) / (max_score - min_score)
    
    # Add normalized scores
    normalized_results = []
    for result, norm_score in zip(results, normalized):
        result_copy = result.copy()
        result_copy["normalized_score"] = float(norm_score)
        normalized_results.append(result_copy)
    
    return normalized_results


def rerank_with_diversity(
    results: List[Dict[str, Any]],
    diversity_weight: float = 0.3,
    top_k: int = 10
) -> List[Dict[str, Any]]:
    """
    Rerank results to promote diversity (MMR - Maximal Marginal Relevance)
    
    This is a simplified version that promotes document diversity
    
    Args:
        results: Input results with scores
        diversity_weight: Weight for diversity vs relevance (0-1)
        top_k: Number of results to return
    
    Returns:
        Reranked results
    """
    if len(results) <= top_k:
        return results
    
    selected = []
    selected_docs: set = set()
    remaining = results.copy()
    
    # Select first result (highest score)
    if remaining:
        first = remaining.pop(0)
        selected.append(first)
        selected_docs.add(first["document_id"])
    
    # Greedily select remaining results
    while len(selected) < top_k and remaining:
        best_idx = 0
        best_score = -1
        
        for idx, result in enumerate(remaining):
            # Relevance score
            relevance = result.get("final_score", result.get("score", 0))
            
            # Diversity penalty if document already selected
            diversity = 0.0 if result["document_id"] in selected_docs else 1.0
            
            # Combined score
            combined = (1 - diversity_weight) * relevance + diversity_weight * diversity
            
            if combined > best_score:
                best_score = combined
                best_idx = idx
        
        # Add best result
        best_result = remaining.pop(best_idx)
        selected.append(best_result)
        selected_docs.add(best_result["document_id"])
    
    # Update ranks
    for rank, result in enumerate(selected, 1):
        result["final_rank"] = rank
    
    logger.info(f"Diversity reranking: selected {len(selected)} results")
    return selected

