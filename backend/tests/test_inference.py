"""
SignBridge AI — Backend Tests: Inference Engine
"""

import numpy as np
import pytest

from app.inference.sequence_buffer import SequenceBuffer
from app.services.prediction_smoother import PredictionSmoother
from app.services.landmark_processor import LandmarkProcessor


def test_sequence_buffer_basic():
    """Test sequence buffer accumulates frames correctly."""
    buffer = SequenceBuffer(sequence_length=5, feature_size=10)

    assert not buffer.is_ready()
    assert buffer.get_frame_count() == 0

    for i in range(5):
        features = np.random.randn(10).astype(np.float32)
        ready = buffer.add_frame(features)

    assert buffer.is_ready()
    seq = buffer.get_sequence()
    assert seq is not None
    assert seq.shape == (5, 10)


def test_sequence_buffer_rolling():
    """Test buffer maintains rolling window."""
    buffer = SequenceBuffer(sequence_length=3, feature_size=5)

    for i in range(10):
        buffer.add_frame(np.ones(5) * i)

    seq = buffer.get_sequence()
    # Should contain frames 7, 8, 9
    assert np.allclose(seq[0], np.ones(5) * 7)
    assert np.allclose(seq[-1], np.ones(5) * 9)


def test_sequence_buffer_clear():
    """Test buffer clear."""
    buffer = SequenceBuffer(sequence_length=3, feature_size=5)
    for i in range(5):
        buffer.add_frame(np.random.randn(5))
    buffer.clear()
    assert buffer.get_frame_count() == 0
    assert not buffer.is_ready()


def test_prediction_smoother_majority():
    """Test smoother requires majority voting."""
    smoother = PredictionSmoother()
    smoother.window_size = 3
    smoother.confidence_threshold = 0.5
    smoother.cooldown_ms = 0

    # Three consistent predictions should commit
    smoother.add_prediction("HELLO", 0.9)
    smoother.add_prediction("HELLO", 0.85)
    result = smoother.add_prediction("HELLO", 0.88)

    assert result is not None
    assert result[0] == "HELLO"


def test_prediction_smoother_inconsistent():
    """Test smoother rejects inconsistent predictions."""
    smoother = PredictionSmoother()
    smoother.window_size = 3
    smoother.confidence_threshold = 0.5
    smoother.cooldown_ms = 0

    smoother.add_prediction("HELLO", 0.9)
    smoother.add_prediction("YES", 0.8)
    result = smoother.add_prediction("NO", 0.85)

    assert result is None  # No majority


def test_prediction_smoother_low_confidence():
    """Test smoother rejects low-confidence predictions."""
    smoother = PredictionSmoother()
    smoother.confidence_threshold = 0.75

    result = smoother.add_prediction("HELLO", 0.3)
    assert result is None


def test_landmark_processor_hand():
    """Test hand landmark normalization."""
    processor = LandmarkProcessor()

    # Create mock hand landmarks (21 points)
    hand = [{"x": 0.5 + i * 0.01, "y": 0.5 + i * 0.01, "z": 0.0} for i in range(21)]

    features = processor.landmarks_to_features(left_hand=hand, right_hand=None, pose=None)
    assert len(features) > 0
    # First landmark (wrist) should be centered at 0 after normalization
    assert abs(features[0]) < 1e-5  # x of wrist
    assert abs(features[1]) < 1e-5  # y of wrist


def test_landmark_processor_empty():
    """Test processor handles empty landmarks."""
    processor = LandmarkProcessor()
    features = processor.landmarks_to_features(left_hand=None, right_hand=None, pose=None)
    # Should return zeros
    assert all(f == 0.0 for f in features)
