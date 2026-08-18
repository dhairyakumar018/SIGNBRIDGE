"""
SignBridge AI — Model Evaluator & Report Generator

Evaluates trained models on the test dataset, computes metrics, and generates visual plots
(accuracy, loss, confusion matrix) and markdown reports.
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import tensorflow as tf

from training.utils import setup_logger

logger = setup_logger("evaluator")


class ModelEvaluator:
    """Evaluates sign recognition models and generates reports/plots."""

    def __init__(self, config: Dict[str, Any], reports_dir: str = "reports"):
        self.config = config
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        model: tf.keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        label_names: List[str],
        history_dict: Dict[str, Any] = None,
        scanner_data: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Runs model inference on test dataset, computes metrics, generates plots and reports.
        """
        print("\n" + "=" * 50)
        print("  RUNNING MODEL EVALUATION ON TEST SET")
        print("=" * 50)

        start_time = time.time()
        predictions = model.predict(X_test, verbose=0)
        inference_time = time.time() - start_time

        y_pred = np.argmax(predictions, axis=1)

        # Core Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # Top-3 Accuracy
        top3_correct = 0
        for i, probs in enumerate(predictions):
            top3 = np.argsort(probs)[-3:]
            if y_test[i] in top3:
                top3_correct += 1
        top3_acc = top3_correct / len(y_test) if len(y_test) > 0 else 0.0

        # Per-class Accuracy
        per_class_acc = {}
        for i, name in enumerate(label_names):
            mask = (y_test == i)
            if np.sum(mask) > 0:
                per_class_acc[name] = float(accuracy_score(y_test[mask], y_pred[mask]))

        cm = confusion_matrix(y_test, y_pred)
        class_report_str = classification_report(y_test, y_pred, target_names=label_names, zero_division=0)

        metrics = {
            "language": self.config.get("language", "ISL"),
            "model_type": self.config.get("model_type", "bilstm"),
            "test_samples": int(len(X_test)),
            "num_classes": len(label_names),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "top1_accuracy": float(acc),
            "top3_accuracy": float(top3_acc),
            "per_class_accuracy": per_class_acc,
            "inference_time_ms_per_sample": float((inference_time / len(X_test)) * 1000) if len(X_test) > 0 else 0.0,
        }

        # Print Test Results Summary
        print(f"  Test Accuracy:   {acc * 100:.2f}%")
        print(f"  Precision:       {prec * 100:.2f}%")
        print(f"  Recall:          {rec * 100:.2f}%")
        print(f"  F1 Score:        {f1 * 100:.2f}%")
        print(f"  Top-3 Accuracy:  {top3_acc * 100:.2f}%")
        print("=" * 50 + "\n")

        # Save Metrics JSON & Classification Report
        with open(self.reports_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        with open(self.reports_dir / "classification_report.txt", "w", encoding="utf-8") as f:
            f.write(class_report_str)

        # Plot Graphs & Matrix
        self.plot_training_curves(history_dict)
        self.plot_confusion_matrix(cm, label_names)

        # Generate Training Report Markdown
        self.generate_training_report(metrics, history_dict, scanner_data, label_names)

        return metrics

    def plot_training_curves(self, history_dict: Dict[str, Any]):
        """Generates accuracy.png and loss.png training curves."""
        if not history_dict or "accuracy" not in history_dict:
            return

        epochs = range(1, len(history_dict["accuracy"]) + 1)

        # Accuracy Plot
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, [a * 100 for a in history_dict["accuracy"]], "b-o", label="Training Accuracy")
        plt.plot(epochs, [a * 100 for a in history_dict["val_accuracy"]], "r-s", label="Validation Accuracy")
        plt.title("SignBridge AI — Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.reports_dir / "accuracy.png", dpi=150)
        plt.close()

        # Loss Plot
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history_dict["loss"], "b-o", label="Training Loss")
        plt.plot(epochs, history_dict["val_loss"], "r-s", label="Validation Loss")
        plt.title("SignBridge AI — Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.reports_dir / "loss.png", dpi=150)
        plt.close()

    def plot_confusion_matrix(self, cm: np.ndarray, label_names: List[str]):
        """Generates confusion_matrix.png heat map."""
        plt.figure(figsize=(max(8, len(label_names)), max(6, len(label_names) * 0.8)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
        plt.title("SignBridge AI — Confusion Matrix")
        plt.xlabel("Predicted Sign")
        plt.ylabel("Ground Truth Sign")
        plt.tight_layout()
        plt.savefig(self.reports_dir / "confusion_matrix.png", dpi=150)
        plt.close()

    def generate_training_report(
        self,
        metrics: Dict[str, Any],
        history_dict: Dict[str, Any],
        scanner_data: Dict[str, Any],
        label_names: List[str],
    ):
        """Generates reports/training_report.md."""
        report_path = self.reports_dir / "training_report.md"

        lines = [
            "# SignBridge AI — Automated Training & Evaluation Report",
            "",
            f"- **Language**: `{metrics['language']}`",
            f"- **Model Type**: `{metrics['model_type']}`",
            f"- **Number of Sign Classes**: `{metrics['num_classes']}`",
            f"- **Test Set Size**: `{metrics['test_samples']} sequences`",
            "",
            "## Overall Test Performance Metrics",
            "",
            f"| Metric | Measured Score |",
            "|--------|----------------|",
            f"| **Test Accuracy** | **{metrics['accuracy'] * 100:.2f}%** |",
            f"| **Precision** | {metrics['precision'] * 100:.2f}% |",
            f"| **Recall** | {metrics['recall'] * 100:.2f}% |",
            f"| **F1 Score** | {metrics['f1_score'] * 100:.2f}% |",
            f"| **Top-3 Accuracy** | {metrics['top3_accuracy'] * 100:.2f}% |",
            f"| **Latency per Sample** | {metrics['inference_time_ms_per_sample']:.2f} ms |",
            "",
            "## Per-Class Accuracy",
            "",
            "| Sign Class | Accuracy |",
            "|------------|----------|",
        ]

        for sign, acc in metrics.get("per_class_accuracy", {}).items():
            lines.append(f"| `{sign}` | {acc * 100:.2f}% |")

        lines.extend([
            "",
            "## Training Artifacts Generated",
            "",
            "- `reports/accuracy.png` — Training & Validation Accuracy Curves",
            "- `reports/loss.png` — Training & Validation Loss Curves",
            "- `reports/confusion_matrix.png` — Confusion Matrix Heatmap",
            "- `reports/metrics.json` — Evaluated Metrics JSON",
            "- `models/best_model.keras` — Trained Keras Model",
            "- `models/labels.json` — Class Label Registry",
            "- `models/preprocessing.json` — Preprocessing Configurations",
            "- `models/model_metadata.json` — Real-Time Inference Metadata",
        ])

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Saved training report to {report_path}")
