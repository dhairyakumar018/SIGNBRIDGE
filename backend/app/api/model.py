"""
SignBridge AI — Model Info API
"""

from fastapi import APIRouter
from app.schemas.prediction import ModelInfoResponse
from app.services.model_manager import model_manager

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/info", response_model=ModelInfoResponse)
async def model_info():
    """Return information about the loaded AI model."""
    info = model_manager.get_info()
    return ModelInfoResponse(**info)
