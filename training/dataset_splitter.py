"""
SignBridge AI — Video-Level Dataset Splitter

Performs stratified video-level dataset splitting to guarantee zero sequence data leakage
between train, validation, and test sets.
"""

import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import train_test_split

from training.utils import setup_logger

logger = setup_logger("dataset_splitter")


class DatasetSplitter:
    """Splits dataset at the VIDEO level to eliminate temporal data leakage."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.train_split = self.config.get("train_split", 0.70)
        self.val_split = self.config.get("val_split", 0.15)
        self.test_split = self.config.get("test_split", 0.15)

    def split_dataset(
        self,
        sequences: List[np.ndarray],
        labels: List[int],
        video_ids: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits sequences by unique video IDs into train/val/test sets.

        Returns:
            (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        if len(sequences) == 0:
            raise ValueError("Cannot split empty sequence dataset!")

        seq_arr = np.array(sequences, dtype=np.float32)
        lbl_arr = np.array(labels, dtype=np.int64)
        vid_arr = np.array(video_ids, dtype=np.int64)

        # Unique video IDs and their corresponding class labels
        unique_videos, first_indices = np.unique(vid_arr, return_index=True)
        unique_labels = lbl_arr[first_indices]

        # 1. Split unique videos into train vs temp (val+test)
        temp_size = self.val_split + self.test_split
        v_train, v_temp, l_train, l_temp = train_test_split(
            unique_videos,
            unique_labels,
            test_size=temp_size,
            random_state=42,
            stratify=unique_labels if len(np.unique(unique_labels)) > 1 else None,
        )

        # 2. Split temp videos into val vs test (50/50 of temp)
        test_ratio = self.test_split / temp_size
        v_val, v_test, _, _ = train_test_split(
            v_temp,
            l_temp,
            test_size=test_ratio,
            random_state=42,
            stratify=l_temp if len(np.unique(l_temp)) > 1 else None,
        )

        set_v_train = set(v_train)
        set_v_val = set(v_val)
        set_v_test = set(v_test)

        # Map sequence masks by video membership
        train_mask = np.array([vid in set_v_train for vid in vid_arr])
        val_mask = np.array([vid in set_v_val for vid in vid_arr])
        test_mask = np.array([vid in set_v_test for vid in vid_arr])

        X_train, y_train = seq_arr[train_mask], lbl_arr[train_mask]
        X_val, y_val = seq_arr[val_mask], lbl_arr[val_mask]
        X_test, y_test = seq_arr[test_mask], lbl_arr[test_mask]

        logger.info("=" * 50)
        logger.info("  VIDEO-LEVEL DATASET SPLIT (ZERO DATA LEAKAGE)")
        logger.info("=" * 50)
        logger.info(f"  Total Videos: {len(unique_videos)}")
        logger.info(f"  Train Videos: {len(v_train)} ({len(X_train)} sequences)")
        logger.info(f"  Val Videos:   {len(v_val)} ({len(X_val)} sequences)")
        logger.info(f"  Test Videos:  {len(v_test)} ({len(X_test)} sequences)")
        logger.info("=" * 50 + "\n")

        return X_train, y_train, X_val, y_val, X_test, y_test
