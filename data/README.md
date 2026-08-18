# Dataset Directory

This directory stores training data for SignBridge AI.

## Structure

```
data/
├── raw/                    # Raw collected sequences
│   ├── HELLO/
│   │   ├── sequence_0001.npy
│   │   ├── sequence_0002.npy
│   │   └── ...
│   ├── THANK_YOU/
│   │   └── ...
│   └── metadata.json
│
├── processed/              # Preprocessed train/val/test splits
│   ├── X_train.npy
│   ├── y_train.npy
│   ├── X_val.npy
│   ├── y_val.npy
│   ├── X_test.npy
│   ├── y_test.npy
│   └── labels.json
│
├── sequences/              # Additional sequence storage
├── labels/                 # Label metadata
└── metadata/               # Dataset metadata
```

## Collecting Data

```bash
python tools/collect_data.py
```

## Preprocessing

```bash
python tools/preprocess.py
```

## Format

Each `.npy` file contains a numpy array of shape `(sequence_length, features)`:
- `sequence_length`: Number of frames (default: 30)
- `features`: Landmark features per frame (default: 258)
  - Left hand: 21 landmarks × 3 (x, y, z) = 63
  - Right hand: 21 landmarks × 3 (x, y, z) = 63
  - Pose: 33 landmarks × 4 (x, y, z, visibility) = 132
