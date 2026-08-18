"""
SignBridge AI — Shared Landmark Normalizer

Implements reference-point normalization for landmark feature vectors.
This exact normalization logic is shared between the training pipeline
and real-time inference to ensure 100% feature representation parity.
"""

import numpy as np
from typing import List, Optional, Dict, Any


class LandmarkNormalizer:
    """Normalizes raw MediaPipe landmarks into scale- and position-invariant features."""

    NUM_HAND_LANDMARKS = 21
    NUM_POSE_LANDMARKS = 33

    # Pose reference points
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24

    def normalize_frame(
        self,
        left_hand: Optional[List[Dict[str, float]]] = None,
        right_hand: Optional[List[Dict[str, float]]] = None,
        pose: Optional[List[Dict[str, float]]] = None,
    ) -> np.ndarray:
        """
        Normalizes a single frame's raw landmarks into a 225-feature vector.

        Returns:
            1D numpy array of shape (225,)
        """
        features = []

        # Left hand (21 landmarks x 3 coords = 63 features)
        left_feats = self._normalize_hand(left_hand)
        features.extend(left_feats)

        # Right hand (21 landmarks x 3 coords = 63 features)
        right_feats = self._normalize_hand(right_hand)
        features.extend(right_feats)

        # Pose (33 landmarks x 3 coords = 99 features)
        pose_feats = self._normalize_pose(pose)
        features.extend(pose_feats)

        return np.array(features, dtype=np.float32)

    def _normalize_hand(self, landmarks: Optional[List[Dict[str, float]]]) -> List[float]:
        """Normalizes hand landmarks relative to wrist (index 0)."""
        num_feats = self.NUM_HAND_LANDMARKS * 3

        if not landmarks or len(landmarks) < self.NUM_HAND_LANDMARKS:
            return [0.0] * num_feats

        coords = np.array([[lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)] for lm in landmarks[:21]])

        # Center on wrist
        wrist = coords[0].copy()
        coords = coords - wrist

        # Scale by max distance from wrist
        max_dist = np.max(np.linalg.norm(coords, axis=1))
        if max_dist > 1e-6:
            coords = coords / max_dist

        return coords.flatten().tolist()

    def _normalize_pose(self, landmarks: Optional[List[Dict[str, float]]]) -> List[float]:
        """Normalizes pose landmarks relative to shoulder midpoint and torso height."""
        num_feats = self.NUM_POSE_LANDMARKS * 3

        if not landmarks or len(landmarks) < self.NUM_POSE_LANDMARKS:
            return [0.0] * num_feats

        coords = np.array([[lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)] for lm in landmarks[:33]])

        # Shoulder center
        left_shoulder = coords[self.LEFT_SHOULDER]
        right_shoulder = coords[self.RIGHT_SHOULDER]
        shoulder_center = (left_shoulder + right_shoulder) / 2.0

        # Torso height reference
        left_hip = coords[self.LEFT_HIP]
        right_hip = coords[self.RIGHT_HIP]
        hip_center = (left_hip + right_hip) / 2.0
        torso_height = np.linalg.norm(shoulder_center - hip_center)

        # Center and scale
        coords = coords - shoulder_center
        if torso_height > 1e-6:
            coords = coords / torso_height

        return coords.flatten().tolist()


# Global normalizer instance
normalizer = LandmarkNormalizer()
