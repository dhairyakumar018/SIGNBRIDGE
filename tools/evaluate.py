"""
SignBridge AI — Model Evaluation Tool

Evaluates a trained model on the test dataset.

Usage:
    python tools/evaluate.py --model models/isl_lstm_v1.keras --data data/processed
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def evaluate(args):
    """Evaluate a trained model."""
    import tensorflow as tf
    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    model_path = Path(args.model)
    data_dir = Path(args.data)

    print("\n" + "=" * 50)
    print("  SignBridge AI — Model Evaluator")
    print("=" * 50)

    # Load model
    print(f"\n  Loading model: {model_path}")
    model = tf.keras.models.load_model(str(model_path))
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")

    # Load test data
    X_test = np.load(str(data_dir / "X_test.npy"))
    y_test = np.load(str(data_dir / "y_test.npy"))

    # Load labels
    labels_path = data_dir / "labels.json"
    with open(labels_path) as f:
        labels_data = json.load(f)
    label_names = labels_data["signs"]

    print(f"\n  Test samples: {len(X_test)}")
    print(f"  Classes: {len(label_names)}")

    # Inference timing
    print("\n  Running inference...")
    start = time.time()
    predictions = model.predict(X_test, verbose=0)
    inference_time = time.time() - start

    y_pred = np.argmax(predictions, axis=1)
    y_probs = np.max(predictions, axis=1)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Top-k accuracy
    top3_correct = 0
    for i, probs in enumerate(predictions):
        top3 = np.argsort(probs)[-3:]
        if y_test[i] in top3:
            top3_correct += 1
    top3_accuracy = top3_correct / len(y_test)

    print("\n  ── Results ──────────────────────────")
    print(f"  Accuracy:       {accuracy:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1 Score:       {f1:.4f}")
    print(f"  Top-1 Accuracy: {accuracy:.4f}")
    print(f"  Top-3 Accuracy: {top3_accuracy:.4f}")
    print(f"\n  ── Performance ─────────────────────")
    print(f"  Total inference: {inference_time:.3f}s")
    print(f"  Per-sample:      {inference_time/len(X_test)*1000:.2f}ms")
    print(f"  Throughput:      {len(X_test)/inference_time:.1f} samples/s")

    # Classification report
    print("\n  ── Per-Class Report ────────────────")
    report = classification_report(y_test, y_pred, target_names=label_names, zero_division=0)
    for line in report.split("\n"):
        print(f"  {line}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n  ── Confusion Matrix ────────────────")
    print(f"  {cm}")

    # Save results
    results = {
        "model": str(model_path),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "top1_accuracy": float(accuracy),
        "top3_accuracy": float(top3_accuracy),
        "inference_time_ms": float(inference_time / len(X_test) * 1000),
        "test_samples": int(len(X_test)),
        "num_classes": int(len(label_names)),
    }

    results_path = Path(args.output) if args.output else model_path.parent / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✅ Results saved to: {results_path}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI Model Evaluator")
    parser.add_argument("--model", default="models/isl_lstm_v1.keras", help="Model path")
    parser.add_argument("--data", default="data/processed", help="Processed data directory")
    parser.add_argument("--output", default=None, help="Output results file")
    args = parser.parse_args()
    evaluate(args)
