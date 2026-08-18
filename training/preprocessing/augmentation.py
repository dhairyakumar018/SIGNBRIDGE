"""
SignBridge AI — Data Augmentation

Augmentation techniques for landmark sequences that preserve sign meaning.
"""

import numpy as np
from typing import Tuple


def augment_sequence(
    sequence: np.ndarray,
    label: int,
    translation_range: float = 0.05,
    scale_range: Tuple[float, float] = (0.9, 1.1),
    rotation_range: float = 0.1,
    noise_std: float = 0.01,
    time_stretch_range: Tuple[float, float] = (0.8, 1.2),
    frame_drop_prob: float = 0.05,
) -> np.ndarray:
    """
    Apply random augmentations to a landmark sequence.

    Args:
        sequence: Array of shape (seq_len, features)
        label: Class label (unused, but kept for API compatibility)
        translation_range: Max random translation
        scale_range: Min/max random scaling
        rotation_range: Max rotation in radians
        noise_std: Gaussian noise standard deviation
        time_stretch_range: Min/max temporal stretch factor
        frame_drop_prob: Probability of dropping a frame

    Returns:
        Augmented sequence of same shape
    """
    augmented = sequence.copy()

    # Random translation
    if np.random.random() > 0.5:
        offset = np.random.uniform(-translation_range, translation_range, size=augmented.shape[1])
        augmented += offset

    # Random scaling
    if np.random.random() > 0.5:
        scale = np.random.uniform(*scale_range)
        augmented *= scale

    # Gaussian noise
    if np.random.random() > 0.5:
        noise = np.random.normal(0, noise_std, size=augmented.shape)
        augmented += noise

    # Temporal stretching (resample to original length)
    if np.random.random() > 0.5:
        factor = np.random.uniform(*time_stretch_range)
        stretched_len = int(len(augmented) * factor)
        if stretched_len > 2:
            indices = np.linspace(0, len(augmented) - 1, stretched_len).astype(int)
            stretched = augmented[indices]
            # Resample back to original length
            resample_indices = np.linspace(0, len(stretched) - 1, len(augmented)).astype(int)
            augmented = stretched[resample_indices]

    # Random frame drop (replace with interpolation)
    if np.random.random() > 0.5:
        for i in range(1, len(augmented) - 1):
            if np.random.random() < frame_drop_prob:
                augmented[i] = (augmented[i - 1] + augmented[i + 1]) / 2

    return augmented.astype(np.float32)


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    augmentation_factor: int = 3,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augment entire dataset by generating multiple variants of each sample.

    Args:
        X: Input sequences (n_samples, seq_len, features)
        y: Labels (n_samples,)
        augmentation_factor: Number of augmented copies per original sample

    Returns:
        (augmented_X, augmented_y) with original + augmented samples
    """
    augmented_X = [X]
    augmented_y = [y]

    for _ in range(augmentation_factor):
        batch = np.array([augment_sequence(seq, label, **kwargs) for seq, label in zip(X, y)])
        augmented_X.append(batch)
        augmented_y.append(y.copy())

    return np.concatenate(augmented_X), np.concatenate(augmented_y)
