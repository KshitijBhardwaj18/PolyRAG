"""
High-level evaluation orchestration
"""
from typing import List, Dict, Any
import time
from uuid import UUID
from loguru import logger

from backend.models.schemas import (
    EvaluationDataset,
    EvaluationQuery,
    EvaluationMetrics,
    EvaluationReport
)
from backend.evaluation.metrics import RAGEvaluator
from backend.db.database import get_db_context
from backend.db.models import Evaluation
from backend.config import settings


class DatasetEvaluator:
    """
    Evaluates RAG system against a dataset of queries
    """
    
    def __init__(self):
        self.rag_evaluator = RAGEvaluator()
    
    def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        retrieval_mode: str = "hybrid",
        top_k: int = 10
    ) -> EvaluationReport:
        """
        Evaluate RAG system on a full dataset
        
        Args:
            dataset: Dataset with queries and ground truth
            retrieval_mode: Retrieval mode to evaluate
            top_k: Number of results to retrieve per query
        
        Returns:
            Evaluation report with metrics
        """
        start_time = time.time()
        
        logger.info(
            f"Starting evaluation: {dataset.name}, "
            f"{len(dataset.queries)} queries, mode={retrieval_mode}"
        )
        
        # Import retriever (avoid circular import)
        if retrieval_mode == "semantic":
            from backend.retrieval.semantic import get_semantic_retriever
            retriever = get_semantic_retriever()
        elif retrieval_mode == "keyword":
            from backend.retrieval.keyword import get_keyword_retriever
            retriever = get_keyword_retriever()
        else:
            from backend.retrieval.hybrid import get_hybrid_retriever
            retriever = get_hybrid_retriever()
        
        # Evaluate each query
        query_results = []
        all_retrieved = []
        all_relevant = []
        
        for eval_query in dataset.queries:
            logger.info(f"Evaluating query: {eval_query.query[:100]}...")
            
            # Retrieve
            results = retriever.retrieve(query=eval_query.query, top_k=top_k)
            retrieved_ids = [r["chunk_id"] for r in results]
            
            # Ground truth
            relevant_ids = [str(chunk_id) for chunk_id in eval_query.relevant_chunk_ids] \
                if eval_query.relevant_chunk_ids else \
                self._get_chunks_for_documents(eval_query.relevant_doc_ids)
            
            # Evaluate
            metrics = self.rag_evaluator.evaluate_retrieval(
                retrieved_chunk_ids=retrieved_ids,
                relevant_chunk_ids=relevant_ids,
                k_values=[1, 5, 10]
            )
            
            # Convert to schema
            query_metrics = EvaluationMetrics(
                query=eval_query.query,
                recall_at_k={
                    1: metrics["recall_at_1"],
                    5: metrics["recall_at_5"],
                    10: metrics["recall_at_10"]
                },
                precision_at_k={
                    1: metrics["precision_at_1"],
                    5: metrics["precision_at_5"],
                    10: metrics["precision_at_10"]
                },
                mrr=metrics["mrr"],
                map_score=metrics["average_precision"],
                retrieved_count=metrics["retrieved_count"],
                relevant_retrieved=metrics["relevant_retrieved"]
            )
            
            query_results.append(query_metrics)
            all_retrieved.append(retrieved_ids)
            all_relevant.append(relevant_ids)
        
        # Aggregate metrics
        avg_metrics = self.rag_evaluator.evaluate_batch(
            all_retrieved=all_retrieved,
            all_relevant=all_relevant,
            k_values=[1, 5, 10]
        )
        
        evaluation_time = (time.time() - start_time) * 1000
        
        # Create report
        report = EvaluationReport(
            dataset_name=dataset.name,
            query_count=len(dataset.queries),
            retrieval_mode=retrieval_mode,
            avg_recall_at_k={
                1: avg_metrics["avg_recall_at_1"],
                5: avg_metrics["avg_recall_at_5"],
                10: avg_metrics["avg_recall_at_10"]
            },
            avg_precision_at_k={
                1: avg_metrics["avg_precision_at_1"],
                5: avg_metrics["avg_precision_at_5"],
                10: avg_metrics["avg_precision_at_10"]
            },
            avg_mrr=avg_metrics["avg_mrr"],
            avg_map=avg_metrics["avg_average_precision"],
            query_results=query_results,
            config={
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "embedding_model": settings.embedding_model,
                "semantic_weight": settings.semantic_weight,
                "keyword_weight": settings.keyword_weight
            },
            evaluation_time_ms=evaluation_time
        )
        
        # Store in database
        self._store_evaluation(report)
        
        logger.info(
            f"Evaluation complete: "
            f"MAP={report.avg_map:.3f}, "
            f"MRR={report.avg_mrr:.3f}, "
            f"Recall@5={report.avg_recall_at_k[5]:.3f}"
        )
        
        return report
    
    def _get_chunks_for_documents(self, document_ids: List[UUID]) -> List[str]:
        """Get all chunk IDs for given document IDs"""
        with get_db_context() as db:
            from backend.db.models import Chunk
            chunks = (
                db.query(Chunk.id)
                .filter(Chunk.document_id.in_([str(doc_id) for doc_id in document_ids]))
                .all()
            )
            return [chunk.id for chunk in chunks]
    
    def _store_evaluation(self, report: EvaluationReport):
        """Store evaluation results in database"""
        try:
            with get_db_context() as db:
                evaluation = Evaluation(
                    dataset_name=report.dataset_name,
                    retrieval_mode=report.retrieval_mode,
                    avg_recall_at_5=report.avg_recall_at_k[5],
                    avg_precision_at_5=report.avg_precision_at_k[5],
                    avg_mrr=report.avg_mrr,
                    avg_map=report.avg_map,
                    query_count=report.query_count,
                    config=report.config,
                    full_results={
                        "query_results": [
                            {
                                "query": qr.query,
                                "recall_at_k": qr.recall_at_k,
                                "precision_at_k": qr.precision_at_k,
                                "mrr": qr.mrr,
                                "map_score": qr.map_score
                            }
                            for qr in report.query_results
                        ]
                    },
                    evaluation_time_ms=report.evaluation_time_ms
                )
                db.add(evaluation)
                db.commit()
                
                logger.info(f"Stored evaluation results: {evaluation.id}")
        except Exception as e:
            logger.error(f"Failed to store evaluation: {e}")

