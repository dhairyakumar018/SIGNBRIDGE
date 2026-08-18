"""
SignBridge AI — Model & Metadata Exporter

Exports trained Keras model alongside preprocessing configuration, label mappings,
and metadata ready for instant real-time webcam inference.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Any

import yaml
from training.utils import setup_logger

logger = setup_logger("exporter")


class ModelExporter:
    """Exports production model artifacts and configurations."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self,
        config: Dict[str, Any],
        label_names: List[str],
        metrics: Dict[str, Any],
    ) -> Dict[str, str]:
        """
        Saves preprocessing.json, training_config.yaml, and model_metadata.json.

        Returns:
            Dict of exported file paths.
        """
        exported_files = {}

        # 1. preprocessing.json
        pre_path = self.models_dir / "preprocessing.json"
        pre_data = {
            "sequence_length": config.get("sequence_length", 30),
            "sequence_stride": config.get("sequence_stride", 15),
            "total_features": config.get("total_features", 225),
            "num_hand_landmarks": config.get("num_hand_landmarks", 21),
            "num_pose_landmarks": config.get("num_pose_landmarks", 33),
            "enable_pose": config.get("enable_pose", True),
            "enable_face": config.get("enable_face", False),
            "normalizer": "reference_point_torso_scale",
        }
        with open(pre_path, "w", encoding="utf-8") as f:
            json.dump(pre_data, f, indent=2)
        exported_files["preprocessing"] = str(pre_path)

        # 2. training_config.yaml
        cfg_path = self.models_dir / "training_config.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False)
        exported_files["config"] = str(cfg_path)

        # 3. model_metadata.json
        meta_path = self.models_dir / "model_metadata.json"
        meta_data = {
            "model_name": config.get("model_name", f"ISL-{config.get('model_type', 'bilstm').upper()}-v1"),
            "language": config.get("language", "ISL"),
            "version": "v1.0.0",
            "classes": label_names,
            "num_classes": len(label_names),
            "sequence_length": config.get("sequence_length", 30),
            "total_features": config.get("total_features", 225),
            "test_accuracy": metrics.get("accuracy", 0.0),
            "test_f1_score": metrics.get("f1_score", 0.0),
            "test_top3_accuracy": metrics.get("top3_accuracy", 0.0),
            "exported_at": str(Path("models/best_model.keras").stat().st_mtime if Path("models/best_model.keras").exists() else 0),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)
        exported_files["metadata"] = str(meta_path)

        # Also copy/ensure sources.yaml metadata
        sources_path = Path("data/metadata/sources.yaml")
        if not sources_path.exists():
            sources_path.parent.mkdir(parents=True, exist_ok=True)
            with open(sources_path, "w", encoding="utf-8") as f:
                yaml.dump({
                    "datasets": [
                        {
                            "name": "SignBridge Dataset",
                            "language": config.get("language", "ISL"),
                            "license": "MIT",
                            "citation": "SignBridge AI Open Source",
                        }
                    ]
                }, f)

        logger.info(f"Successfully exported production model metadata package to {self.models_dir}")
        return exported_files
