"""
SignBridge AI — Evaluation Metrics

Computes comprehensive evaluation metrics for sign recognition models.
"""

import numpy as np
from typing import Dict, List


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray, label_names: List[str]) -> Dict:
    """
    Compute comprehensive evaluation metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_probs: Prediction probabilities (n_samples, n_classes)
        label_names: Class names

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Top-k accuracy
    top3_correct = sum(
        1 for i, probs in enumerate(y_probs) if y_true[i] in np.argsort(probs)[-3:]
    )
    top3_accuracy = top3_correct / len(y_true)

    # Per-class accuracy
    per_class = {}
    for i, name in enumerate(label_names):
        mask = y_true == i
        if mask.sum() > 0:
            per_class[name] = float(accuracy_score(y_true[mask], y_pred[mask]))

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "top1_accuracy": float(accuracy),
        "top3_accuracy": float(top3_accuracy),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
