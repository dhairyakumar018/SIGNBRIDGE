"""
================================================================================
SignBridge AI — Master Automated Video → Sign Language Training Pipeline
================================================================================

One-command automated machine learning pipeline for Indian Sign Language (ISL).

Workflow:
  Video Files (data/raw/<CLASS>/*.mp4)
       ↓
  Dataset Scanner & Validation
       ↓
  SHA256 Landmark Extraction & Caching (.npz)
       ↓
  Reference Normalization & Temporal Sequence Creation
       ↓
  Video-Level Dataset Splitting (Train/Val/Test)
       ↓
  Data Augmentation
       ↓
  BiLSTM / GRU Model Training (Callbacks & Checkpointing)
       ↓
  Evaluation (Metrics, Confusion Matrix & Training Curves)
       ↓
  Production Model Export (models/best_model.keras + metadata)
       ↓
  Ready for Real-Time Inference

Usage:
  python train_pipeline.py
  python train_pipeline.py --stage all
  python train_pipeline.py --dataset data/raw --epochs 100 --batch-size 32
  python train_pipeline.py --resume
"""

import sys
import json
import argparse
from pathlib import Path
import numpy as np

from training.utils import (
    setup_logger,
    load_config,
    detect_hardware,
    print_hardware_summary,
)
from training.dataset_scanner import DatasetScanner
from training.landmark_extractor import VideoLandmarkExtractor
from training.sequence_builder import SequenceBuilder
from training.dataset_splitter import DatasetSplitter
from training.augmentation import augment_dataset
from training.trainer import ModelTrainer
from training.evaluator import ModelEvaluator
from training.exporter import ModelExporter

logger = setup_logger("master_pipeline")


def run_pipeline(args):
    """Executes the master automated training pipeline."""
    print("\n" + "=" * 60)
    print("  SignBridge AI — AUTOMATED VIDEO TRAINING PIPELINE")
    print("=" * 60 + "\n")

    # Load Config
    config_path = args.config if hasattr(args, "config") else "configs/training.yaml"
    config = load_config(config_path)

    # CLI Overrides
    if getattr(args, "dataset", None):
        config["raw_data_dir"] = args.dataset
    if getattr(args, "epochs", None):
        config["epochs"] = args.epochs
    if getattr(args, "batch_size", None):
        config["batch_size"] = args.batch_size
    if getattr(args, "sequence_length", None):
        config["sequence_length"] = args.sequence_length

    # Hardware Detection
    hw_info = detect_hardware()
    print_hardware_summary(hw_info)

    stage = getattr(args, "stage", "all").lower()

    # Step 1 & 2: Dataset Scanner & Validation
    scanner = DatasetScanner(raw_dir=config["raw_data_dir"], config=config)
    scan_report = scanner.scan_dataset()

    if scan_report["total_valid"] == 0:
        print("\n" + "!" * 60)
        print("  ERROR: No valid sign-language videos found in data/raw/")
        print("  Please add sign language videos into category subfolders:")
        print("    data/raw/HELLO/video01.mp4")
        print("    data/raw/THANK_YOU/video01.mp4")
        print("    data/raw/YES/video01.mp4")
        print("!" * 60 + "\n")
        return False

    if stage == "scan":
        print("✅ Scan stage completed.")
        return True

    # Step 3: MediaPipe Landmark Extraction & SHA256 Caching
    extractor = VideoLandmarkExtractor(processed_dir=config["processed_data_dir"], config=config)
    extraction_report = extractor.process_all_videos(scan_report)
    extractor.close()

    if extraction_report["total_extracted"] == 0:
        print("ERROR: Failed to extract landmarks from any video.")
        return False

    if stage == "extract":
        print("✅ Extraction stage completed.")
        return True

    # Step 4: Temporal Sequence Creation
    builder = SequenceBuilder(config=config)
    sequences, labels, video_ids = builder.build_dataset_sequences(
        extracted_data=extraction_report["processed_data"],
        label_map=scan_report["label_map"],
    )

    if stage == "preprocess":
        print("✅ Preprocess stage completed.")
        return True

    # Step 5: Video-Level Dataset Split
    splitter = DatasetSplitter(config=config)
    X_train, y_train, X_val, y_val, X_test, y_test = splitter.split_dataset(
        sequences=sequences,
        labels=labels,
        video_ids=video_ids,
    )

    # Step 6: Data Augmentation
    if config.get("enable_augmentation", True):
        aug_factor = config.get("augmentation_factor", 2)
        print(f"Applying data augmentation (factor: {aug_factor}x)...")
        X_train, y_train = augment_dataset(X_train, y_train, augmentation_factor=aug_factor, config=config)
        print(f"Augmented training set size: {X_train.shape}\n")

    if stage == "split":
        return True

    # Step 7: Model Building & Training
    trainer = ModelTrainer(config=config, models_dir=config.get("models_dir", "models"))
    best_model, history_dict = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_classes=scan_report["num_classes"],
        resume=getattr(args, "resume", False),
    )

    if stage == "train":
        print("✅ Training stage completed.")
        return True

    # Step 8: Evaluation & Plot Generation
    evaluator = ModelEvaluator(config=config, reports_dir=config.get("reports_dir", "reports"))
    metrics = evaluator.evaluate(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        label_names=scan_report["classes"],
        history_dict=history_dict,
        scanner_data=scan_report,
    )

    # Step 9: Export Model Package for Real-time Inference
    exporter = ModelExporter(models_dir=config.get("models_dir", "models"))
    exported_files = exporter.export(
        config=config,
        label_names=scan_report["classes"],
        metrics=metrics,
    )

    # Final Summary Report
    print("\n" + "=" * 60)
    print("  SIGNBRIDGE TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Language:       {config.get('language', 'ISL')}")
    print(f"  Classes:        {scan_report['num_classes']} {scan_report['classes']}")
    print(f"  Total Videos:   {scan_report['total_valid']}")
    print(f"  Total Sequences:{len(sequences)}")
    print(f"  Test Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"  F1 Score:       {metrics['f1_score'] * 100:.2f}%")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy'] * 100:.2f}%")
    print("-" * 60)
    print(f"  Trained Model:  models/best_model.keras")
    print(f"  Class Labels:   models/labels.json")
    print(f"  Metadata:       models/model_metadata.json")
    print(f"  Training Report:reports/training_report.md")
    print("=" * 60)
    print("  READY FOR REAL-TIME WEBCAM INFERENCE")
    print("=" * 60 + "\n")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI Master Training Pipeline")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["scan", "extract", "preprocess", "train", "evaluate", "all"],
        help="Pipeline execution stage",
    )
    parser.add_argument("--config", default="configs/training.yaml", help="Path to YAML config")
    parser.add_argument("--dataset", default=None, help="Raw dataset directory")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs override")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override")
    parser.add_argument("--sequence-length", type=int, default=None, help="Sequence length override")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")

    args = parser.parse_args()
    success = run_pipeline(args)
    if not success:
        sys.exit(1)
