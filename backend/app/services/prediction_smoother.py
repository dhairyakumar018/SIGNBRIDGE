"""
SignBridge AI — Prediction Smoother

Implements prediction stabilization through:
- Rolling prediction window with majority voting
- Confidence thresholding
- Cooldown period between word commits
- Duplicate suppression
"""

import time
from collections import Counter
from typing import Optional, Tuple

from app.core.config import settings
from app.core.logger import logger


class PredictionSmoother:
    """
    Stabilizes raw predictions into confident, committed sign recognitions.
    Prevents jittery output by requiring consistent predictions over multiple frames.
    """

    def __init__(self):
        self.window: list = []
        self.window_size: int = settings.smoothing_window
        self.confidence_threshold: float = settings.confidence_threshold
        self.cooldown_ms: int = settings.word_cooldown_ms
        self.last_commit_time: float = 0
        self.last_committed_sign: Optional[str] = None

    def add_prediction(self, sign: str, confidence: float) -> Optional[Tuple[str, float]]:
        """
        Add a new prediction to the smoothing window.

        Returns:
            (sign, confidence) if a sign should be committed, None otherwise.
        """
        # If no hands detected or low confidence, reset window and last committed sign after pause
        if sign == "NO_HANDS_DETECTED" or confidence < self.confidence_threshold:
            self.window.append(("_LOW_CONF_", confidence))
            self._trim_window()
            if sign == "NO_HANDS_DETECTED":
                self.last_committed_sign = None
            return None

        self.window.append((sign, confidence))
        self._trim_window()

        # Check if we have enough predictions
        if len(self.window) < self.window_size:
            return None

        # Majority voting over the window
        signs_in_window = [s for s, c in self.window if s != "_LOW_CONF_"]
        if not signs_in_window:
            return None

        counter = Counter(signs_in_window)
        most_common_sign, count = counter.most_common(1)[0]

        # Require majority (more than half the window)
        if count < (self.window_size // 2 + 1):
            return None

        # Average confidence for the majority sign
        avg_confidence = sum(
            c for s, c in self.window if s == most_common_sign
        ) / count

        # Cooldown check
        now = time.time() * 1000  # ms
        if now - self.last_commit_time < self.cooldown_ms:
            return None

        # Duplicate suppression
        if most_common_sign == self.last_committed_sign:
            return None

        # Commit the sign
        self.last_commit_time = now
        self.last_committed_sign = most_common_sign
        self.window.clear()

        logger.info(f"[CONFIRMED] Committed sign: {most_common_sign} (confidence: {avg_confidence:.2f})")
        return (most_common_sign, avg_confidence)

    def _trim_window(self):
        """Keep window at configured size."""
        while len(self.window) > self.window_size * 2:
            self.window.pop(0)

    def reset(self):
        """Reset the smoother state."""
        self.window.clear()
        self.last_commit_time = 0
        self.last_committed_sign = None

    def allow_duplicate(self):
        """Allow the same sign to be committed again (e.g., user explicitly repeats)."""
        self.last_committed_sign = None
