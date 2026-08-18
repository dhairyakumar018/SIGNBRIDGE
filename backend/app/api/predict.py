"""
SignBridge AI — Prediction API (REST)
"""

from fastapi import APIRouter, HTTPException
from app.schemas.prediction import (
    SequenceInput,
    FeatureSequenceInput,
    PredictionResponse,
)
from app.inference.engine import create_engine
from app.core.config import settings

router = APIRouter(prefix="/predict", tags=["prediction"])


@router.post("", response_model=PredictionResponse)
async def predict_sequence(data: FeatureSequenceInput):
    """
    Predict a sign from a pre-computed feature sequence.
    Expects a list of feature vectors (one per frame).
    """
    if not data.sequence or len(data.sequence) == 0:
        raise HTTPException(status_code=400, detail="Empty sequence provided")

    engine = create_engine()
    result = engine.process_feature_sequence(data.sequence)

    return PredictionResponse(
        sign=result["sign"],
        confidence=result["confidence"],
        is_demo=result.get("is_demo", True),
        model=result.get("model", settings.model_name),
        top_predictions=result.get("top_predictions"),
    )


@router.post("/sequence", response_model=PredictionResponse)
async def predict_landmark_sequence(data: SequenceInput):
    """
    Predict a sign from a sequence of raw landmark frames.
    Each frame contains left_hand, right_hand, and pose landmarks.
    """
    if not data.sequence or len(data.sequence) == 0:
        raise HTTPException(status_code=400, detail="Empty sequence provided")

    engine = create_engine()

    # Process each frame through the engine
    result = {}
    for frame in data.sequence:
        left_hand = [lm.model_dump() for lm in frame.left_hand] if frame.left_hand else None
        right_hand = [lm.model_dump() for lm in frame.right_hand] if frame.right_hand else None
        pose = [lm.model_dump() for lm in frame.pose] if frame.pose else None

        result = engine.process_landmarks(
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose,
        )

    # Get the final prediction
    raw = result.get("raw_prediction", {})
    if not raw:
        raise HTTPException(status_code=422, detail="Could not generate prediction from sequence")

    return PredictionResponse(
        sign=raw.get("sign", "UNKNOWN"),
        confidence=raw.get("confidence", 0.0),
        is_demo=raw.get("is_demo", True),
        model=settings.model_name,
        top_predictions=raw.get("top_predictions"),
    )
