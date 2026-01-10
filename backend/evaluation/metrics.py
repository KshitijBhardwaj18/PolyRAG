"""
RAG evaluation metrics
"""
from typing import List, Dict, Any, Set
import numpy as np
from loguru import logger


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Calculate Recall@K
    
    Recall@K = (# relevant items in top-K) / (# total relevant items)
    
    Args:
        retrieved_ids: List of retrieved item IDs (in rank order)
        relevant_ids: List of ground truth relevant item IDs
        k: Cut-off rank
    
    Returns:
        Recall@K score (0.0 to 1.0)
    """
    if not relevant_ids:
        return 0.0
    
    retrieved_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    relevant_retrieved = len(retrieved_k & relevant_set)
    return relevant_retrieved / len(relevant_set)


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Calculate Precision@K
    
    Precision@K = (# relevant items in top-K) / K
    
    Args:
        retrieved_ids: List of retrieved item IDs (in rank order)
        relevant_ids: List of ground truth relevant item IDs
        k: Cut-off rank
    
    Returns:
        Precision@K score (0.0 to 1.0)
    """
    if k == 0:
        return 0.0
    
    retrieved_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    relevant_retrieved = len(retrieved_k & relevant_set)
    return relevant_retrieved / k


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR)
    
    MRR = 1 / rank of first relevant item
    
    Args:
        retrieved_ids: List of retrieved item IDs (in rank order)
        relevant_ids: List of ground truth relevant item IDs
    
    Returns:
        MRR score (0.0 to 1.0)
    """
    relevant_set = set(relevant_ids)
    
    for rank, item_id in enumerate(retrieved_ids, 1):
        if item_id in relevant_set:
            return 1.0 / rank
    
    return 0.0


def average_precision(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    Calculate Average Precision (AP)
    
    AP = (sum of P@k for each relevant item) / (# relevant items)
    
    Args:
        retrieved_ids: List of retrieved item IDs (in rank order)
        relevant_ids: List of ground truth relevant item IDs
    
    Returns:
        AP score (0.0 to 1.0)
    """
    if not relevant_ids:
        return 0.0
    
    relevant_set = set(relevant_ids)
    precisions = []
    relevant_count = 0
    
    for rank, item_id in enumerate(retrieved_ids, 1):
        if item_id in relevant_set:
            relevant_count += 1
            precision = relevant_count / rank
            precisions.append(precision)
    
    if not precisions:
        return 0.0
    
    return sum(precisions) / len(relevant_set)


def mean_average_precision(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]]
) -> float:
    """
    Calculate Mean Average Precision (MAP) across multiple queries
    
    Args:
        all_retrieved: List of retrieved ID lists (one per query)
        all_relevant: List of relevant ID lists (one per query)
    
    Returns:
        MAP score (0.0 to 1.0)
    """
    if len(all_retrieved) != len(all_relevant):
        raise ValueError("Number of retrieved and relevant lists must match")
    
    if not all_retrieved:
        return 0.0
    
    aps = [
        average_precision(retrieved, relevant)
        for retrieved, relevant in zip(all_retrieved, all_relevant)
    ]
    
    return sum(aps) / len(aps)


def ndcg_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
    relevance_scores: Dict[str, float] = None
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG@K)
    
    Args:
        retrieved_ids: List of retrieved item IDs (in rank order)
        relevant_ids: List of ground truth relevant item IDs
        k: Cut-off rank
        relevance_scores: Optional dict mapping item IDs to relevance scores
                         If None, binary relevance (1 for relevant, 0 otherwise)
    
    Returns:
        NDCG@K score (0.0 to 1.0)
    """
    # Binary relevance if no scores provided
    if relevance_scores is None:
        relevance_scores = {item_id: 1.0 for item_id in relevant_ids}
    
    # Calculate DCG
    dcg = 0.0
    for rank, item_id in enumerate(retrieved_ids[:k], 1):
        rel = relevance_scores.get(item_id, 0.0)
        dcg += rel / np.log2(rank + 1)
    
    # Calculate IDCG (ideal DCG)
    ideal_scores = sorted(
        [relevance_scores.get(item_id, 0.0) for item_id in relevant_ids],
        reverse=True
    )[:k]
    
    idcg = 0.0
    for rank, rel in enumerate(ideal_scores, 1):
        idcg += rel / np.log2(rank + 1)
    
    if idcg == 0.0:
        return 0.0
    
    return dcg / idcg


def context_overlap(context: str, reference: str) -> float:
    """
    Calculate overlap between retrieved context and reference text
    
    Simple word-level overlap metric
    
    Args:
        context: Retrieved context text
        reference: Reference/ground truth text
    
    Returns:
        Overlap score (0.0 to 1.0)
    """
    context_words = set(context.lower().split())
    reference_words = set(reference.lower().split())
    
    if not reference_words:
        return 0.0
    
    overlap = len(context_words & reference_words)
    return overlap / len(reference_words)


class RAGEvaluator:
    """
    Comprehensive RAG evaluation
    """
    
    def evaluate_retrieval(
        self,
        retrieved_chunk_ids: List[str],
        relevant_chunk_ids: List[str],
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, Any]:
        """
        Evaluate retrieval quality
        
        Args:
            retrieved_chunk_ids: Retrieved chunk IDs in rank order
            relevant_chunk_ids: Ground truth relevant chunk IDs
            k_values: K values for Recall@K and Precision@K
        
        Returns:
            Dict of metrics
        """
        metrics = {}
        
        # Recall@K and Precision@K
        for k in k_values:
            metrics[f"recall_at_{k}"] = recall_at_k(
                retrieved_chunk_ids, relevant_chunk_ids, k
            )
            metrics[f"precision_at_{k}"] = precision_at_k(
                retrieved_chunk_ids, relevant_chunk_ids, k
            )
        
        # MRR
        metrics["mrr"] = mean_reciprocal_rank(
            retrieved_chunk_ids, relevant_chunk_ids
        )
        
        # MAP
        metrics["average_precision"] = average_precision(
            retrieved_chunk_ids, relevant_chunk_ids
        )
        
        # NDCG@K
        for k in k_values:
            metrics[f"ndcg_at_{k}"] = ndcg_at_k(
                retrieved_chunk_ids, relevant_chunk_ids, k
            )
        
        # Count metrics
        metrics["retrieved_count"] = len(retrieved_chunk_ids)
        metrics["relevant_count"] = len(relevant_chunk_ids)
        metrics["relevant_retrieved"] = len(
            set(retrieved_chunk_ids) & set(relevant_chunk_ids)
        )
        
        return metrics
    
    def evaluate_batch(
        self,
        all_retrieved: List[List[str]],
        all_relevant: List[List[str]],
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, Any]:
        """
        Evaluate multiple queries and return averaged metrics
        
        Args:
            all_retrieved: List of retrieved chunk ID lists
            all_relevant: List of relevant chunk ID lists
            k_values: K values for metrics
        
        Returns:
            Dict of averaged metrics
        """
        if len(all_retrieved) != len(all_relevant):
            raise ValueError("Number of queries must match")
        
        # Evaluate each query
        query_metrics = []
        for retrieved, relevant in zip(all_retrieved, all_relevant):
            metrics = self.evaluate_retrieval(retrieved, relevant, k_values)
            query_metrics.append(metrics)
        
        # Average across queries
        avg_metrics = {}
        if query_metrics:
            for key in query_metrics[0].keys():
                values = [m[key] for m in query_metrics]
                avg_metrics[f"avg_{key}"] = np.mean(values)
        
        avg_metrics["query_count"] = len(all_retrieved)
        
        return avg_metrics
    
    def evaluate_faithfulness(
        self,
        answer: str,
        context: str,
        use_llm: bool = False
    ) -> float:
        """
        Evaluate if answer is faithful to context
        
        Args:
            answer: Generated answer
            context: Retrieved context
            use_llm: If True, use LLM-as-judge (requires API key)
                    If False, use simple overlap heuristic
        
        Returns:
            Faithfulness score (0.0 to 1.0)
        """
        if use_llm:
            # TODO: Implement LLM-based faithfulness evaluation
            logger.warning("LLM-based faithfulness not yet implemented, using heuristic")
            return self._faithfulness_heuristic(answer, context)
        else:
            return self._faithfulness_heuristic(answer, context)
    
    def _faithfulness_heuristic(self, answer: str, context: str) -> float:
        """
        Simple heuristic: check if answer words are in context
        """
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())
        
        if not answer_words:
            return 0.0
        
        # Remove common stop words for better signal
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'
        }
        answer_words = answer_words - stop_words
        
        if not answer_words:
            return 0.5  # Neutral if only stop words
        
        words_in_context = len(answer_words & context_words)
        return words_in_context / len(answer_words)

