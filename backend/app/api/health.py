"""
SignBridge AI — Health Check API
"""

from fastapi import APIRouter
from app.schemas.prediction import HealthResponse
from app.services.model_manager import model_manager
from app.core.config import settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Application health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model_manager.is_loaded,
        demo_mode=model_manager.is_demo,
        device=model_manager.device,
        version="1.0.0",
    )
