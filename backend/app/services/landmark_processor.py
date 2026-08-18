"""
SignBridge AI — Landmark Processor

Normalizes raw MediaPipe landmarks into feature vectors suitable for the AI model.
Normalization makes recognition invariant to camera distance, user height, and position.
"""

import numpy as np
from typing import List, Optional, Dict
from app.core.config import settings
from app.core.logger import logger


class LandmarkProcessor:
    """Processes and normalizes raw landmark data into feature vectors."""

    # MediaPipe hand landmark indices
    WRIST = 0
    NUM_HAND_LANDMARKS = 21
    NUM_POSE_LANDMARKS = 33

    # Pose landmark indices for reference points
    POSE_LEFT_SHOULDER = 11
    POSE_RIGHT_SHOULDER = 12
    POSE_LEFT_HIP = 23
    POSE_RIGHT_HIP = 24

    def landmarks_to_features(
        self,
        left_hand: Optional[List[Dict]] = None,
        right_hand: Optional[List[Dict]] = None,
        pose: Optional[List[Dict]] = None,
    ) -> np.ndarray:
        """
        Convert raw landmark data into a normalized feature vector.

        Args:
            left_hand: List of 21 {x, y, z} landmarks for left hand
            right_hand: List of 21 {x, y, z} landmarks for right hand
            pose: List of 33 {x, y, z, visibility} pose landmarks

        Returns:
            1D numpy array of normalized features
        """
        features = []

        # Process left hand (21 landmarks × 3 = 63 features)
        left_features = self._process_hand(left_hand)
        features.extend(left_features)

        # Process right hand (21 landmarks × 3 = 63 features)
        right_features = self._process_hand(right_hand)
        features.extend(right_features)

        # Process pose (33 landmarks × 4 = 132 features) if enabled
        if settings.enable_pose:
            pose_features = self._process_pose(pose)
            features.extend(pose_features)

        return np.array(features, dtype=np.float32)

    def _process_hand(self, landmarks: Optional[List[Dict]]) -> List[float]:
        """
        Normalize hand landmarks relative to the wrist.
        Centers at wrist and scales by max distance from wrist.
        """
        num_features = self.NUM_HAND_LANDMARKS * 3  # x, y, z per landmark

        if landmarks is None or len(landmarks) == 0:
            return [0.0] * num_features

        if len(landmarks) != self.NUM_HAND_LANDMARKS:
            logger.warning(f"Expected {self.NUM_HAND_LANDMARKS} hand landmarks, got {len(landmarks)}")
            return [0.0] * num_features

        # Extract coordinates
        coords = np.array([[lm.get("x", 0), lm.get("y", 0), lm.get("z", 0)] for lm in landmarks])

        # Normalize: center on wrist
        wrist = coords[self.WRIST].copy()
        coords = coords - wrist

        # Scale by max distance from wrist
        max_dist = np.max(np.linalg.norm(coords, axis=1))
        if max_dist > 1e-6:
            coords = coords / max_dist

        return coords.flatten().tolist()

    def _process_pose(self, landmarks: Optional[List[Dict]]) -> List[float]:
        """
        Normalize pose landmarks relative to the midpoint between shoulders.
        Scales by torso height (shoulder to hip distance).
        """
        num_features = self.NUM_POSE_LANDMARKS * 4  # x, y, z, visibility

        if landmarks is None or len(landmarks) == 0:
            return [0.0] * num_features

        if len(landmarks) < self.NUM_POSE_LANDMARKS:
            # Pad with zeros if fewer landmarks
            padded = [0.0] * num_features
            for i, lm in enumerate(landmarks):
                base = i * 4
                padded[base] = lm.get("x", 0)
                padded[base + 1] = lm.get("y", 0)
                padded[base + 2] = lm.get("z", 0)
                padded[base + 3] = lm.get("visibility", 0)
            return padded

        # Extract coordinates with visibility
        coords = np.array([
            [lm.get("x", 0), lm.get("y", 0), lm.get("z", 0), lm.get("visibility", 0)]
            for lm in landmarks
        ])

        # Reference point: midpoint between shoulders
        left_shoulder = coords[self.POSE_LEFT_SHOULDER, :3]
        right_shoulder = coords[self.POSE_RIGHT_SHOULDER, :3]
        center = (left_shoulder + right_shoulder) / 2

        # Scale reference: torso height
        left_hip = coords[self.POSE_LEFT_HIP, :3]
        right_hip = coords[self.POSE_RIGHT_HIP, :3]
        hip_center = (left_hip + right_hip) / 2
        torso_height = np.linalg.norm(center - hip_center)

        # Normalize position (keep visibility unchanged)
        normalized = coords.copy()
        normalized[:, :3] = normalized[:, :3] - center
        if torso_height > 1e-6:
            normalized[:, :3] = normalized[:, :3] / torso_height

        return normalized.flatten().tolist()


# Singleton instance
landmark_processor = LandmarkProcessor()
