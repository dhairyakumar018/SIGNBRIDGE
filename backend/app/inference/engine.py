"""
SignBridge AI — Inference Engine

Central inference pipeline that connects:
  Landmarks → Processor → Sequence Buffer → Model → Smoother → Prediction

Supports both real model inference and demo mode.
"""

import numpy as np
from typing import Optional, Dict, Tuple

from app.core.config import settings
from app.core.logger import logger
from app.services.model_manager import model_manager
from app.services.landmark_processor import landmark_processor
from app.services.prediction_smoother import PredictionSmoother
from app.inference.sequence_buffer import SequenceBuffer


class InferenceEngine:
    """
    Orchestrates the full inference pipeline.
    Each WebSocket connection gets its own engine instance to maintain independent state.
    """

    def __init__(self):
        self.sequence_buffer = SequenceBuffer()
        self.smoother = PredictionSmoother()
        self.frame_count: int = 0
        self.last_raw_prediction: Optional[Dict] = None

    def process_landmarks(
        self,
        left_hand: Optional[list] = None,
        right_hand: Optional[list] = None,
        pose: Optional[list] = None,
    ) -> Dict:
        """
        Process a single frame of landmarks through the full pipeline.

        Args:
            left_hand: Raw left hand landmarks
            right_hand: Raw right hand landmarks
            pose: Raw pose landmarks

        Returns:
            Dict with prediction results and status
        """
        self.frame_count += 1

        # Step 1: Convert landmarks to normalized feature vector
        features = landmark_processor.landmarks_to_features(
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose,
        )

        # Step 2: Add to sequence buffer
        is_ready = self.sequence_buffer.add_frame(features)

        result = {
            "frame": self.frame_count,
            "buffer_progress": self.sequence_buffer.get_progress(),
            "buffer_frames": self.sequence_buffer.get_frame_count(),
            "sequence_length": settings.sequence_length,
            "has_left_hand": left_hand is not None and len(left_hand) > 0,
            "has_right_hand": right_hand is not None and len(right_hand) > 0,
            "has_pose": pose is not None and len(pose) > 0,
        }

        # Step 3: If buffer is ready, run inference
        if is_ready:
            sequence = self.sequence_buffer.get_sequence()
            if sequence is not None:
                sign, confidence, top_predictions = model_manager.predict(sequence)

                self.last_raw_prediction = {
                    "sign": sign,
                    "confidence": confidence,
                    "top_predictions": top_predictions,
                    "is_demo": model_manager.is_demo,
                }

                result["raw_prediction"] = self.last_raw_prediction

                # Step 4: Apply prediction smoothing
                committed = self.smoother.add_prediction(sign, confidence)
                if committed:
                    committed_sign, committed_confidence = committed
                    result["committed_sign"] = committed_sign
                    result["committed_confidence"] = committed_confidence
                    result["is_demo"] = model_manager.is_demo
        else:
            # Not enough frames yet — return buffer status only
            result["raw_prediction"] = self.last_raw_prediction

        return result

    def process_feature_sequence(self, sequence: list) -> Dict:
        """
        Process a pre-computed feature sequence directly.

        Args:
            sequence: List of feature vectors (list of lists of floats)

        Returns:
            Dict with prediction results
        """
        seq_array = np.array(sequence, dtype=np.float32)
        sign, confidence, top_predictions = model_manager.predict(seq_array)

        return {
            "sign": sign,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "is_demo": model_manager.is_demo,
            "model": settings.model_name,
        }

    def reset(self):
        """Reset engine state."""
        self.sequence_buffer.clear()
        self.smoother.reset()
        self.frame_count = 0
        self.last_raw_prediction = None


# Factory function — each connection gets its own engine
def create_engine() -> InferenceEngine:
    return InferenceEngine()
