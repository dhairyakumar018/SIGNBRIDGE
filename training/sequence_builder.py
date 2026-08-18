"""
SignBridge AI — Temporal Sequence Builder

Converts variable-length video landmark sequences into fixed-length temporal sequences
using sliding windows, frame sampling, and padding.
"""

import numpy as np
from typing import Dict, List, Tuple, Any

from training.utils import setup_logger

logger = setup_logger("sequence_builder")


class SequenceBuilder:
    """Converts landmark arrays into fixed-length sequence tensors."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.sequence_length = self.config.get("sequence_length", 30)
        self.sequence_stride = self.config.get("sequence_stride", 15)
        self.total_features = self.config.get("total_features", 225)

    def build_sequences_for_video(self, video_landmarks: np.ndarray) -> List[np.ndarray]:
        """
        Converts a single video's landmark array (N, 225) into fixed (30, 225) sequence windows.

        Args:
            video_landmarks: np.ndarray of shape (num_frames, features)

        Returns:
            List of np.ndarray each of shape (sequence_length, total_features)
        """
        num_frames, num_feats = video_landmarks.shape
        sequences = []

        # Pad feature dimension if needed
        if num_feats < self.total_features:
            padded = np.zeros((num_frames, self.total_features), dtype=np.float32)
            padded[:, :num_feats] = video_landmarks
            video_landmarks = padded

        # Case 1: Short video (fewer frames than sequence_length)
        if num_frames < self.sequence_length:
            seq = np.zeros((self.sequence_length, self.total_features), dtype=np.float32)
            # Repeat/pad frames
            indices = np.linspace(0, num_frames - 1, self.sequence_length).astype(int)
            seq = video_landmarks[indices]
            sequences.append(seq)

        # Case 2: Exact length
        elif num_frames == self.sequence_length:
            sequences.append(video_landmarks.astype(np.float32))

        # Case 3: Long video — sliding window with sequence_stride
        else:
            start = 0
            while start + self.sequence_length <= num_frames:
                window = video_landmarks[start : start + self.sequence_length].astype(np.float32)
                sequences.append(window)
                start += self.sequence_stride

            # Ensure the tail end is captured if last window missed it
            if start < num_frames and len(sequences) == 0:
                window = video_landmarks[-self.sequence_length:].astype(np.float32)
                sequences.append(window)

        return sequences

    def build_dataset_sequences(
        self,
        extracted_data: Dict[str, List[np.ndarray]],
        label_map: Dict[str, int],
    ) -> Tuple[List[np.ndarray], List[int], List[int]]:
        """
        Builds dataset sequences from all extracted video landmarks.

        Returns:
            (sequences_list, labels_list, video_ids_list)
            video_ids_list maps each sequence back to its unique source video ID for video-level splitting!
        """
        all_sequences = []
        all_labels = []
        all_video_ids = []

        video_counter = 0

        for class_name, video_landmarks_list in extracted_data.items():
            if class_name not in label_map:
                continue

            class_idx = label_map[class_name]

            for v_lms in video_landmarks_list:
                seqs = self.build_sequences_for_video(v_lms)
                for seq in seqs:
                    all_sequences.append(seq)
                    all_labels.append(class_idx)
                    all_video_ids.append(video_counter)

                video_counter += 1

        logger.info(
            f"Built {len(all_sequences)} total sequences from {video_counter} videos "
            f"(seq_len={self.sequence_length}, stride={self.sequence_stride})"
        )

        return all_sequences, all_labels, all_video_ids
