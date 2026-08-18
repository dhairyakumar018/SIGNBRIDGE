"""
SignBridge AI — Landmark Sequence Data Augmentation

Applies realistic transformations (translation, scaling, Gaussian noise,
temporal stretching, frame dropping) to landmark sequence tensors.
"""

import numpy as np
from typing import Tuple, Dict, Any


def augment_sequence(
    sequence: np.ndarray,
    label: int,
    translation_range: float = 0.04,
    scale_range: Tuple[float, float] = (0.92, 1.08),
    noise_std: float = 0.008,
    time_stretch_range: Tuple[float, float] = (0.85, 1.15),
    frame_drop_prob: float = 0.04,
) -> np.ndarray:
    """
    Augments a single (sequence_length, features) sequence tensor.

    Args:
        sequence: np.ndarray of shape (seq_len, features)
        label: Class index

    Returns:
        Augmented sequence tensor
    """
    aug = sequence.copy()

    # 1. Random spatial translation
    if np.random.random() < 0.5:
        offset = np.random.uniform(-translation_range, translation_range, size=aug.shape[1])
        aug += offset

    # 2. Random uniform scaling
    if np.random.random() < 0.5:
        scale = np.random.uniform(*scale_range)
        aug *= scale

    # 3. Add low-magnitude Gaussian noise
    if np.random.random() < 0.5:
        noise = np.random.normal(0, noise_std, size=aug.shape)
        aug += noise

    # 4. Temporal stretch/compress with linear resampling
    if np.random.random() < 0.4:
        factor = np.random.uniform(*time_stretch_range)
        stretched_len = max(3, int(len(aug) * factor))
        indices = np.linspace(0, len(aug) - 1, stretched_len).astype(int)
        stretched = aug[indices]
        # Resample back to original length
        resampled_idx = np.linspace(0, len(stretched) - 1, len(aug)).astype(int)
        aug = stretched[resampled_idx]

    # 5. Temporal frame drop with interpolation
    if np.random.random() < 0.3:
        for i in range(1, len(aug) - 1):
            if np.random.random() < frame_drop_prob:
                aug[i] = (aug[i - 1] + aug[i + 1]) / 2.0

    return aug.astype(np.float32)


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    augmentation_factor: int = 2,
    config: Dict[str, Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augments entire dataset by generating `augmentation_factor` synthetic copies per sample.
    """
    if X.shape[0] == 0:
        return X, y

    augmented_X = [X]
    augmented_y = [y]

    for _ in range(augmentation_factor):
        batch = np.array([augment_sequence(seq, label) for seq, label in zip(X, y)])
        augmented_X.append(batch)
        augmented_y.append(y.copy())

    X_final = np.concatenate(augmented_X, axis=0)
    y_final = np.concatenate(augmented_y, axis=0)

    return X_final, y_final
