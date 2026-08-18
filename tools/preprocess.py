"""
SignBridge AI — Data Preprocessing Tool

Processes raw collected data into train/val/test splits ready for model training.

Usage:
    python tools/preprocess.py
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split


def preprocess(args):
    """Preprocess raw data into training-ready format."""
    raw_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        print(f"ERROR: Input directory not found: {raw_dir}")
        return

    print("\n" + "=" * 50)
    print("  SignBridge AI — Data Preprocessor")
    print("=" * 50)

    # Collect all sequences
    all_sequences = []
    all_labels = []
    label_map = {}
    label_idx = 0

    for sign_dir in sorted(raw_dir.iterdir()):
        if not sign_dir.is_dir():
            continue

        sign_name = sign_dir.name
        sequences = list(sign_dir.glob("*.npy"))

        if len(sequences) == 0:
            continue

        label_map[sign_name] = label_idx
        print(f"  {sign_name}: {len(sequences)} sequences")

        for seq_path in sequences:
            try:
                seq = np.load(str(seq_path))
                all_sequences.append(seq)
                all_labels.append(label_idx)
            except Exception as e:
                print(f"  WARNING: Failed to load {seq_path}: {e}")

        label_idx += 1

    if len(all_sequences) == 0:
        print("\n  ERROR: No sequences found!")
        return

    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    print(f"\n  Total sequences: {len(X)}")
    print(f"  Sequence shape: {X.shape}")
    print(f"  Classes: {len(label_map)}")

    # Train/val/test split (70/15/15)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"\n  Train: {len(X_train)}")
    print(f"  Val:   {len(X_val)}")
    print(f"  Test:  {len(X_test)}")

    # Save
    np.save(str(out_dir / "X_train.npy"), X_train)
    np.save(str(out_dir / "y_train.npy"), y_train)
    np.save(str(out_dir / "X_val.npy"), X_val)
    np.save(str(out_dir / "y_val.npy"), y_val)
    np.save(str(out_dir / "X_test.npy"), X_test)
    np.save(str(out_dir / "y_test.npy"), y_test)

    # Save label map
    labels_path = out_dir / "labels.json"
    # Invert label map for lookup
    inv_map = {v: k for k, v in label_map.items()}
    labels_data = {
        "signs": [inv_map[i] for i in range(len(inv_map))],
        "label_map": label_map,
        "num_classes": len(label_map),
        "sequence_length": X.shape[1] if len(X.shape) > 1 else 0,
        "num_features": X.shape[2] if len(X.shape) > 2 else 0,
    }
    with open(labels_path, "w") as f:
        json.dump(labels_data, f, indent=2)

    print(f"\n  ✅ Data saved to: {out_dir}")
    print(f"  ✅ Labels saved to: {labels_path}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI Data Preprocessor")
    parser.add_argument("--input-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory")
    args = parser.parse_args()
    preprocess(args)
