"""
SignBridge AI — Training Pipeline

Main training script for ISL sign recognition models.

Usage:
    python training/train.py
    python training/train.py --model bilstm --epochs 100 --batch-size 32
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np


def train(args):
    """Main training pipeline."""
    import tensorflow as tf
    from training.models.lstm_model import get_model
    from training.preprocessing.augmentation import augment_dataset
    from training.preprocessing.normalizer import normalize_dataset
    from training.evaluation.metrics import compute_metrics

    print("\n" + "=" * 60)
    print("  SignBridge AI — Training Pipeline")
    print("=" * 60)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────
    print("\n  Loading data...")
    X_train = np.load(str(data_dir / "X_train.npy"))
    y_train = np.load(str(data_dir / "y_train.npy"))
    X_val = np.load(str(data_dir / "X_val.npy"))
    y_val = np.load(str(data_dir / "y_val.npy"))
    X_test = np.load(str(data_dir / "X_test.npy"))
    y_test = np.load(str(data_dir / "y_test.npy"))

    with open(data_dir / "labels.json") as f:
        labels_data = json.load(f)
    label_names = labels_data["signs"]
    num_classes = len(label_names)

    sequence_length = X_train.shape[1]
    num_features = X_train.shape[2]

    print(f"  Train: {X_train.shape}")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")
    print(f"  Classes: {num_classes}")
    print(f"  Sequence: {sequence_length} frames × {num_features} features")

    # ── Data augmentation ────────────────────────────────
    if args.augment:
        print(f"\n  Augmenting data (factor: {args.augment_factor})...")
        X_train, y_train = augment_dataset(X_train, y_train, augmentation_factor=args.augment_factor)
        print(f"  Augmented train: {X_train.shape}")

    # ── Normalize ────────────────────────────────────────
    print("\n  Normalizing...")
    X_train, mean, std = normalize_dataset(X_train)
    # Apply same normalization to val/test
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    # Save normalization params
    norm_path = output_dir / "normalization.npz"
    np.savez(str(norm_path), mean=mean, std=std)

    # ── Build model ──────────────────────────────────────
    print(f"\n  Building model: {args.model}")
    model = get_model(
        model_type=args.model,
        sequence_length=sequence_length,
        num_features=num_features,
        num_classes=num_classes,
        lstm_units=args.lstm_units,
        num_lstm_layers=args.num_layers,
        dropout_rate=args.dropout,
        dense_units=args.dense_units,
    )
    model.summary()

    # ── Callbacks ────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ── Train ────────────────────────────────────────────
    print(f"\n  Training for {args.epochs} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Evaluate ─────────────────────────────────────────
    print("\n  Evaluating on test set...")
    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    metrics = compute_metrics(y_test, y_pred, predictions, label_names)

    print("\n  ── Results ──────────────────────────")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  Precision:      {metrics['precision']:.4f}")
    print(f"  Recall:         {metrics['recall']:.4f}")
    print(f"  F1 Score:       {metrics['f1_score']:.4f}")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy']:.4f}")

    # ── Save ─────────────────────────────────────────────
    model_name = f"isl_{args.model}_v1"
    model_path = output_dir / f"{model_name}.keras"
    model.save(str(model_path))
    print(f"\n  ✅ Model saved: {model_path}")

    # Save labels
    labels_output = {
        "signs": label_names,
        "special_commands": ["SPACE", "DELETE", "CLEAR", "PERIOD", "QUESTION", "CONFIRM"],
        "version": f"{args.model}-v1",
    }
    labels_path = output_dir / "labels.json"
    with open(labels_path, "w") as f:
        json.dump(labels_output, f, indent=2)

    # Save config
    config = {
        "model_type": args.model,
        "model_name": f"ISL-{args.model.upper()}-v1",
        "sequence_length": int(sequence_length),
        "num_features": int(num_features),
        "num_classes": int(num_classes),
        "lstm_units": args.lstm_units,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "dense_units": args.dense_units,
        "epochs_trained": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy": metrics["accuracy"],
        "test_f1": metrics["f1_score"],
    }
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Save evaluation results
    eval_path = output_dir / "evaluation_results.json"
    with open(eval_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"  ✅ Labels: {labels_path}")
    print(f"  ✅ Config: {config_path}")
    print(f"  ✅ Evaluation: {eval_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI Training Pipeline")
    parser.add_argument("--data-dir", default="data/processed", help="Processed data directory")
    parser.add_argument("--output-dir", default="models", help="Output directory for model")
    parser.add_argument("--model", default="bilstm", choices=["bilstm", "gru"], help="Model type")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lstm-units", type=int, default=128, help="LSTM/GRU units")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of recurrent layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--dense-units", type=int, default=64, help="Dense layer units")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--augment", action="store_true", default=True, help="Enable augmentation")
    parser.add_argument("--augment-factor", type=int, default=3, help="Augmentation factor")
    args = parser.parse_args()
    train(args)
