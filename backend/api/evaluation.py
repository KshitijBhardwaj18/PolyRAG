"""
Evaluation endpoints
"""
from fastapi import APIRouter, HTTPException
from typing import List
from loguru import logger

from backend.models.schemas import EvaluationDataset, EvaluationReport
from backend.evaluation.evaluator import DatasetEvaluator
from backend.db.database import get_db_context
from backend.db.models import Evaluation

router = APIRouter()
evaluator = DatasetEvaluator()


@router.post("/run", response_model=EvaluationReport)
async def run_evaluation(
    dataset: EvaluationDataset,
    retrieval_mode: str = "hybrid",
    top_k: int = 10
):
    """
    Run evaluation on a dataset
    
    Args:
        dataset: Dataset with queries and ground truth
        retrieval_mode: "semantic", "keyword", or "hybrid"
        top_k: Number of results to retrieve per query
    
    Returns:
        Evaluation report with metrics
    """
    try:
        report = evaluator.evaluate_dataset(
            dataset=dataset,
            retrieval_mode=retrieval_mode,
            top_k=top_k
        )
        return report
    except Exception as e:
        logger.error(f"Evaluation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
async def get_evaluation_history(limit: int = 20):
    """Get evaluation history"""
    try:
        with get_db_context() as db:
            evaluations = (
                db.query(Evaluation)
                .order_by(Evaluation.created_at.desc())
                .limit(limit)
                .all()
            )
            
            return [
                {
                    "id": ev.id,
                    "dataset_name": ev.dataset_name,
                    "retrieval_mode": ev.retrieval_mode,
                    "query_count": ev.query_count,
                    "avg_recall_at_5": ev.avg_recall_at_5,
                    "avg_precision_at_5": ev.avg_precision_at_5,
                    "avg_mrr": ev.avg_mrr,
                    "avg_map": ev.avg_map,
                    "created_at": ev.created_at,
                    "evaluation_time_ms": ev.evaluation_time_ms
                }
                for ev in evaluations
            ]
    except Exception as e:
        logger.error(f"Error getting evaluation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{evaluation_id}")
async def get_evaluation_detail(evaluation_id: str):
    """Get detailed evaluation results"""
    try:
        with get_db_context() as db:
            evaluation = (
                db.query(Evaluation)
                .filter(Evaluation.id == evaluation_id)
                .first()
            )
            
            if not evaluation:
                raise HTTPException(status_code=404, detail="Evaluation not found")
            
            return {
                "id": evaluation.id,
                "dataset_name": evaluation.dataset_name,
                "retrieval_mode": evaluation.retrieval_mode,
                "query_count": evaluation.query_count,
                "avg_recall_at_5": evaluation.avg_recall_at_5,
                "avg_precision_at_5": evaluation.avg_precision_at_5,
                "avg_mrr": evaluation.avg_mrr,
                "avg_map": evaluation.avg_map,
                "config": evaluation.config,
                "full_results": evaluation.full_results,
                "created_at": evaluation.created_at,
                "evaluation_time_ms": evaluation.evaluation_time_ms
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting evaluation detail: {e}")
        raise HTTPException(status_code=500, detail=str(e))

