"""
SignBridge AI — Pydantic Schemas

Request/response models for the prediction API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


# ── Request Models ──────────────────────────────────────────

class LandmarkPoint(BaseModel):
    """A single landmark point."""
    x: float
    y: float
    z: float
    visibility: Optional[float] = None


class LandmarkInput(BaseModel):
    """Single-frame landmark input for prediction."""
    left_hand: Optional[List[LandmarkPoint]] = Field(None, description="21 left hand landmarks")
    right_hand: Optional[List[LandmarkPoint]] = Field(None, description="21 right hand landmarks")
    pose: Optional[List[LandmarkPoint]] = Field(None, description="33 pose landmarks")
    timestamp: Optional[float] = None


class SequenceInput(BaseModel):
    """Multi-frame sequence input for temporal prediction."""
    sequence: List[LandmarkInput] = Field(..., description="Sequence of landmark frames")
    sequence_length: Optional[int] = Field(None, description="Expected sequence length")


class FeatureVectorInput(BaseModel):
    """Pre-computed feature vector input."""
    features: List[float] = Field(..., description="Flattened normalized landmark features")
    timestamp: Optional[float] = None


class FeatureSequenceInput(BaseModel):
    """Pre-computed feature sequence input."""
    sequence: List[List[float]] = Field(..., description="Sequence of feature vectors")


# ── Response Models ─────────────────────────────────────────

class PredictionResponse(BaseModel):
    """Prediction result from the AI model."""
    sign: str = Field(..., description="Predicted sign class")
    confidence: float = Field(..., description="Prediction confidence 0-1")
    is_demo: bool = Field(default=False, description="Whether this is a demo prediction")
    model: Optional[str] = Field(None, description="Model that produced the prediction")
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())
    top_predictions: Optional[List[dict]] = Field(None, description="Top-k predictions")


class ModelInfoResponse(BaseModel):
    """Model information."""
    name: str
    version: str
    device: str
    labels: List[str]
    num_classes: int
    sequence_length: int
    total_features: int
    is_loaded: bool
    is_demo: bool


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    model_loaded: bool = False
    demo_mode: bool = True
    device: str = "cpu"
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
