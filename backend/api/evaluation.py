"""
Evaluation endpoints (placeholder for now)
"""
from fastapi import APIRouter, HTTPException
from loguru import logger

router = APIRouter()


@router.post("/run")
async def run_evaluation():
    """
    Run evaluation on a dataset
    
    TODO: Implement in next commit
    """
    return {
        "message": "Evaluation endpoint - implementation coming in next commit",
        "status": "not_implemented"
    }


@router.get("/history")
async def get_evaluation_history():
    """Get evaluation history"""
    return {
        "message": "Evaluation history - implementation coming in next commit",
        "evaluations": []
    }

