"""
SignBridge AI — Landmark Normalizer

Normalizes raw landmarks for consistent model input.
"""

import numpy as np


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    """
    Normalize a landmark sequence.
    Ensures zero-mean and unit variance across features.

    Args:
        sequence: Array of shape (seq_len, features)

    Returns:
        Normalized sequence
    """
    mean = np.mean(sequence, axis=0)
    std = np.std(sequence, axis=0)
    std[std < 1e-6] = 1.0  # Prevent division by zero
    return ((sequence - mean) / std).astype(np.float32)


def normalize_dataset(X: np.ndarray) -> tuple:
    """
    Normalize entire dataset and return normalization parameters.

    Returns:
        (normalized_X, mean, std)
    """
    # Compute global stats across all sequences
    flat = X.reshape(-1, X.shape[-1])
    mean = np.mean(flat, axis=0)
    std = np.std(flat, axis=0)
    std[std < 1e-6] = 1.0

    normalized = (X - mean) / std
    return normalized.astype(np.float32), mean, std
