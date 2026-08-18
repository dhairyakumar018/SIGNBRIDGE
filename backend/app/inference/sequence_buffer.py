"""
SignBridge AI — Sequence Buffer

Rolling buffer that accumulates landmark frames for temporal sign recognition.
When the buffer is full, it provides a complete sequence for model inference.
"""

import numpy as np
from typing import Optional
from app.core.config import settings


class SequenceBuffer:
    """
    Rolling buffer for landmark sequences.
    Maintains a fixed-length window of the most recent frames.
    """

    def __init__(self, sequence_length: Optional[int] = None, feature_size: Optional[int] = None):
        self.sequence_length = sequence_length or settings.sequence_length
        self.feature_size = feature_size or settings.total_features
        self.buffer: list = []

    def add_frame(self, features: np.ndarray) -> bool:
        """
        Add a frame's features to the buffer.

        Args:
            features: 1D numpy array of landmark features for one frame.

        Returns:
            True if the buffer is full and ready for inference.
        """
        if len(features) != self.feature_size:
            # Pad or truncate to expected size
            padded = np.zeros(self.feature_size, dtype=np.float32)
            copy_len = min(len(features), self.feature_size)
            padded[:copy_len] = features[:copy_len]
            self.buffer.append(padded)
        else:
            self.buffer.append(features.astype(np.float32))

        # Keep only the latest frames
        if len(self.buffer) > self.sequence_length:
            self.buffer = self.buffer[-self.sequence_length:]

        return self.is_ready()

    def is_ready(self) -> bool:
        """Check if buffer has enough frames for inference."""
        return len(self.buffer) >= self.sequence_length

    def get_sequence(self) -> Optional[np.ndarray]:
        """
        Get the current sequence as a numpy array.

        Returns:
            numpy array of shape (sequence_length, feature_size) or None if not ready.
        """
        if not self.is_ready():
            return None

        # Return the most recent sequence_length frames
        sequence = np.array(self.buffer[-self.sequence_length:], dtype=np.float32)
        return sequence

    def get_progress(self) -> float:
        """Get buffer fill progress as a fraction (0.0 to 1.0)."""
        return min(len(self.buffer) / self.sequence_length, 1.0)

    def get_frame_count(self) -> int:
        """Get current number of frames in buffer."""
        return len(self.buffer)

    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()
